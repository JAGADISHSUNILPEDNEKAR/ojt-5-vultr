# Vultr deployment (single VM)

One Ubuntu 24.04 VM runs the whole `docker-compose.yml` stack (Postgres, Redis,
API, inference worker, frontend) plus Caddy for HTTPS. CPU inference only.

- Server: Vultr `vhp-4c-8gb` (4 vCPU, 8 GB RAM, 4 GB swap), Mumbai.
- URL: `https://<ip-with-dashes>.sslip.io` — sslip.io resolves the name to the IP,
  Caddy obtains a Let's Encrypt certificate for it. A real domain works the same:
  point an A record at the server and set `SITE_HOST` to it.
- Code lives in `/opt/ojt5`; secrets in `/opt/ojt5/.env` (mode 600, see `env.example`).

## Redeploy after a change

From the repo root on your machine:

```bash
git ls-files -z --cached --others --exclude-standard \
  | rsync -a --from0 --files-from=- ./ root@SERVER_IP:/opt/ojt5/
ssh root@SERVER_IP 'cd /opt/ojt5 && docker compose -f docker-compose.yml \
  -f deploy/vultr/docker-compose.vultr.yml up -d --build'
```

## Operate

```bash
ssh root@SERVER_IP
cd /opt/ojt5
alias dc='docker compose -f docker-compose.yml -f deploy/vultr/docker-compose.vultr.yml'
dc ps                 # status
dc logs -f worker     # inference logs
dc restart backend
```

Data lives in Docker volumes (`postgres-data`, `app-data`, `redis-data`); they
survive `up --build` and reboots, but not destroying the VM. Automatic backups
are off.

## Notes

- `EMAIL_PROVIDER=disabled`: password-reset emails are not sent. Configure SMTP
  (`EMAIL_PROVIDER=smtp`, `SMTP_*`, `EMAIL_FROM`) to enable them.
- The DICOM v2 toolchain (Greedy, HD-BET) is only in the root `Dockerfile`, not
  `docker/Dockerfile.backend`; NIfTI upload works, DICOM v2 preprocessing does not.
- Vultr bills the VM hourly until it is destroyed, stopped or not.
