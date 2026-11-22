"""Command-line entry point for one training run, or one session of it (plan step R2; checklist items 7 and 14).

    python -m ml.train.run --arm M0 --seed 0 --purpose development --epochs 3 --run-dir RUN \
        --data-root DATA --case-lists LISTS [--device cuda] [--provider kaggle] [--cache-dir CACHE] \
        [--num-workers 2] [--stop-after-epoch N]

Before anything is read or written it refuses unless:

- `LISTS/training.csv` and `LISTS/validation.csv` hash to the drawn lists in `docs/research/case_lists.json`;
- `--data-root` holds exactly the case folders of those two lists, and nothing else. It is meant to be a links-only
  root, so no other case, the locked hold-out included, is reachable through it;
- every case folder is a real folder, or a link into one common folder, and holds exactly its five files: regular
  files, not links, with one link each (CODE-4);
- the arm can train now: M2 and M3 only once the register states every S10 setting, approved
  (`DegradationAugmentation.from_protocol`; a confirmatory run also needs S7 and B4 approved);
- for a confirmatory run: the git tree is clean, every decision the arm depends on is approved (`RunConfig`), and
  `--epochs` is the approved epoch budget;
- a resumed run still has the input-file table it started with;
- a confirmatory run has the training subset's reference, `docs/research/training_subset.json` (`ml.eval.subset`,
  CODE-4), and any reference that exists is well-formed.

It then builds guarded sources (the guard sees every ID before any file is opened) and hashes every input file. With
the training subset's reference, always present for a confirmatory run, that table must be the subset's, and every
later read is checked against it (CODE-4). It then builds datasets, records the session, and trains or resumes with
`trainer.train`. It writes `run_manifest.json` (`ml.train.manifest`) at the end of every session that changed the
run, whatever its outcome; a session killed outright is counted at the next start. Messages give counts and hashes,
never case IDs.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from ml.eval import caselists, protocol, subset
from ml.train import manifest, recipe, trainer
from ml.train.config import ConfirmatoryBlocked, RunConfig
from ml.train.data import MODALITY_ORDER, GuardedCaseSource, PatchDataset, PreprocessedCache
from ml.train.sampler import DegradationAugmentation, SequenceDropout, UnresolvedDecision

SCRIPT = "ml.train.run"


class RunRefused(RuntimeError):
    """A run was refused before anything was read or written."""


def _drawn_hashes() -> dict:
    lists = json.loads(trainer.CASE_LISTS_MANIFEST.read_text())["lists"]
    return {"training": lists["training"]["sha256"], "validation": lists["validation"]["sha256"]}


def read_drawn_lists(lists_dir) -> tuple[list[str], list[str]]:
    """The training and validation IDs, only if each list hashes to its drawn value."""
    lists_dir, drawn = Path(lists_dir).expanduser(), _drawn_hashes()
    out = {}
    for part in ("training", "validation"):
        ids = caselists.read_id_csv(lists_dir / f"{part}.csv")
        digest = caselists.case_list_sha256(ids)
        if digest != drawn[part]:
            raise RunRefused(f"the {part} list hashes to {digest[:8]}…, not the drawn {drawn[part][:8]}… (docs/research/case_lists.json)")
        out[part] = ids
    return out["training"], out["validation"]


def check_data_root(data_root, allowed) -> None:
    """The data root holds exactly the allowed case folders and nothing else (counts only, never IDs).

    Every entry must be an allowed case's folder, or a link to a folder of the same name, and every link resolves into
    one common folder. Each case folder holds exactly its five files: regular files, not links, with one link each
    (CODE-4 (b)). No other file, folder or link is reachable through it. Nothing is read: names and metadata only.
    """
    root = Path(data_root).expanduser()
    if not root.is_dir():
        raise RunRefused("the data root does not exist")
    entries = list(root.iterdir())
    allowed = set(allowed)
    extra = [p for p in entries if p.name not in allowed]
    if extra:
        raise RunRefused(f"the data root holds {len(extra)} entr{'y' if len(extra) == 1 else 'ies'} outside the training and "
                         "validation lists; use a links-only root with just those cases")
    not_folders = [p for p in entries if not p.is_dir()]
    if not_folders:
        raise RunRefused(f"{len(not_folders)} entr{'y' if len(not_folders) == 1 else 'ies'} of the data root are not case folders")
    relinked = [p for p in entries if p.is_symlink() and p.resolve().name != p.name]
    if relinked:
        raise RunRefused(f"{len(relinked)} link(s) in the data root point to a folder with another case's name")
    missing = allowed - {p.name for p in entries}
    if missing:
        raise RunRefused(f"the data root lacks {len(missing)} of the {len(allowed)} training and validation cases")
    links = [p for p in entries if p.is_symlink()]
    if len({p.resolve().parent for p in links}) > 1:
        raise RunRefused(f"the data root's {len(links)} links resolve into more than one folder; link every case from one common root")
    malformed = sum(1 for p in entries if not _holds_exactly_its_files(p))
    if malformed:
        raise RunRefused(f"{malformed} case folder(s) do not hold exactly their five files (regular files, not links, one link each)")


def _holds_exactly_its_files(entry: Path) -> bool:
    """`<id>_{t1,t1ce,t2,flair,seg}.nii.gz` and nothing else: regular files, not links, one link each, inside the folder."""
    folder = entry.resolve()
    expected = {f"{entry.name}_{seq}.nii.gz" for seq in (*MODALITY_ORDER, "seg")}
    try:
        names = os.listdir(folder)
        if set(names) != expected:
            return False
        for name in names:
            st = os.lstat(folder / name)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or (folder / name).resolve().parent != folder:
                return False
    except OSError:
        return False
    return True


def _approved_epoch_budget():
    """The approved `epoch_budget` value, or None while it is not approved."""
    p = protocol.PARAMS_BY_KEY["epoch_budget"]
    return p.value if p.review_status == "APPROVED" else None


def check_epoch_budget(epochs: int) -> None:
    """A confirmatory run trains for exactly the approved budget (S6, D2)."""
    budget = _approved_epoch_budget()
    if budget is None:
        return  # require_confirmatory_ready refuses a run whose budget is not approved
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise RunRefused("the approved epoch budget is not a single whole number, so it cannot be checked here")
    if epochs != budget:
        raise RunRefused(f"--epochs {epochs} is not the approved epoch budget ({budget})")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ml.train.run", description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", required=True, choices=("M0", "M1", "M2", "M3"))
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--purpose", required=True, choices=("development", "confirmatory"))
    ap.add_argument("--epochs", required=True, type=int)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--case-lists", required=True, help="directory holding training.csv and validation.csv")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--provider", default="unspecified", help="where the run executes, for the manifest (e.g. kaggle)")
    ap.add_argument("--cache-dir", default=None, help="preprocessed-case cache (outside git); omitted: preprocess on the fly")
    ap.add_argument("--num-workers", type=int, default=recipe.OPTIM.num_workers)
    ap.add_argument("--stop-after-epoch", type=int, default=None, help="end this session after that epoch; rerun to resume")
    return ap


def main(argv=None, *, locked=None) -> int:
    """`locked` is for tests only; a real run loads the locked list the guard is configured with."""
    args = _parser().parse_args(argv)
    try:
        train_ids, val_ids = read_drawn_lists(args.case_lists)
        check_data_root(args.data_root, [*train_ids, *val_ids])
        degradation = None
        if args.arm in ("M2", "M3"):  # only once the register states every S10 setting, approved (L-5)
            try:
                degradation = DegradationAugmentation.from_protocol(args.arm)
            except UnresolvedDecision as exc:
                raise RunRefused(f"{args.arm} needs degradation augmentation, which waits for S10, S7 and B4: {exc}") from None
        config = RunConfig(args.arm, args.seed, args.purpose, epochs=args.epochs,
                           **({"degradation": degradation} if degradation is not None else {}))
        try:
            git = manifest.git_state(trainer.REPO_ROOT)
        except (OSError, subprocess.SubprocessError):
            raise RunRefused("the git state is unavailable: run from a git checkout, so the manifest can name its commit") from None
        if args.purpose == "confirmatory" and not git["clean"]:
            raise RunRefused("a confirmatory run needs a clean git tree")
        config.require_confirmatory_ready()  # the trainer checks again; refusing here keeps the run directory unwritten
        if args.purpose == "confirmatory":
            check_epoch_budget(args.epochs)
        if (Path(args.run_dir) / "run_record.json").exists() and not (Path(args.run_dir) / manifest.INPUTS_NAME).exists():
            raise RunRefused("the run exists but its input-file table is missing, so a resume can't be checked against it")
        # CODE-4: hash-only, written from the build's provenance record; a confirmatory run needs it
        reference = subset.require_reference() if args.purpose == "confirmatory" else subset.load_reference()
    except (RunRefused, ConfirmatoryBlocked, subset.SubsetRefused, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if manifest.settle_session(run_dir):  # the previous session was killed before it could close (e.g. a time limit)
        _write_manifest(run_dir)
    log = run_dir / "access_log.jsonl"
    purpose = f"{args.purpose} training, {args.arm} seed {args.seed}"
    train_src = GuardedCaseSource(args.data_root, train_ids, mode="training", purpose=purpose, log_path=log, locked=locked, script=SCRIPT)
    val_src = GuardedCaseSource(args.data_root, val_ids, mode="validation", purpose=purpose, log_path=log, locked=locked, script=SCRIPT)

    table = manifest.input_hashes([train_src, val_src])
    if reference is not None:  # always for a confirmatory run; for a development run, once the reference exists
        try:
            subset.check_table(table, reference)
        except subset.SubsetRefused as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        for src in (train_src, val_src):
            src.pin_reference(table)  # every later read is checked against it (CODE-4 (d))
    inputs_path = run_dir / manifest.INPUTS_NAME
    if inputs_path.exists() and json.loads(inputs_path.read_text()) != table:
        print("refused: the input files differ from the ones this run started with", file=sys.stderr)
        return 2
    if not inputs_path.exists():
        tmp = inputs_path.with_name(inputs_path.name + ".tmp")
        tmp.write_text(json.dumps(table, sort_keys=True) + "\n")
        tmp.replace(inputs_path)
    session = manifest.session_entry(provider=args.provider, device=args.device, git=git, sources=[train_src, val_src],
                                     inputs_sha256=manifest.table_sha256(table), dependencies=config.dependencies())

    dropout = SequenceDropout.from_protocol() if args.arm in ("M1", "M3") else None  # S4: M1 and M3
    cache = (lambda src: PreprocessedCache(args.cache_dir, src)) if args.cache_dir else (lambda src: None)
    train_ds = PatchDataset(train_src, augment=True, cache=cache(train_src), dropout=dropout, degradation=degradation, arm=args.arm)
    val_ds = PatchDataset(val_src, augment=False, cache=cache(val_src))
    manifest.open_session(run_dir, session)
    try:
        result = trainer.train(config, run_dir=run_dir, train_dataset=train_ds, val_dataset=val_ds, device=args.device,
                               num_workers=args.num_workers, stop_after_epoch=args.stop_after_epoch)
    finally:
        if manifest.settle_session(run_dir):  # only sessions that changed the run
            _write_manifest(run_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "final_checkpoint"}, sort_keys=True))
    return 0


def _write_manifest(run_dir) -> None:
    """Best effort: a run without a valid manifest can't pass the allowlist, and a failure here must not mask the trainer's."""
    try:
        manifest.write(run_dir, manifest.build(run_dir, validation_configured=True))
    except (manifest.ManifestError, OSError, KeyError, ValueError) as exc:
        print(f"no run manifest written: {exc if isinstance(exc, manifest.ManifestError) else type(exc).__name__}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
