from app.services.job_service import JobService
from app.db.session import get_session
from app.db.models import JobRecord
from app.core.constants import JobStatus, JobType

def test_phase7_stale_job_recovery(app):
    """A restart must not leave a job QUEUED or RUNNING with no case behind it.

    These rows have no case and no result. Recovery fails them with an
    inspectable code instead of the old blanket 'abandoned' failure, and a
    second pass does not change the terminal rows.
    """
    db_session = next(get_session())
    job_svc = JobService(db_session)
    job1 = job_svc.create_job("case_123", JobType.PREDICT)
    job_svc.transition(job1.job_id, JobStatus.QUEUED, JobStatus.RUNNING)

    job2 = job_svc.create_job("case_456", JobType.PREDICT)
    db_session.commit()

    recovered = job_svc.recover_stale_jobs()
    assert recovered == 2
    db_session.commit()

    assert job1.status == JobStatus.FAILED.value
    assert job2.status == JobStatus.FAILED.value
    assert job1.error_code == "JOB_INTERRUPTED"
    assert job2.error_code == "JOB_INTERRUPTED"
    assert "no longer available" in job1.error_message
    assert job_svc.recover_stale_jobs() == 0
