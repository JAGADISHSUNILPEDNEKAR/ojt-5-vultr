from fastapi import APIRouter

from app.api.v1.activity import router as activity_router
from app.api.v1.cases import router as cases_router
from app.api.v1.deidentification import router as deidentification_router
from app.api.v1.dicom import router as dicom_router
from app.api.v1.health import router as health_router
from app.api.v1.interop import router as interop_router
from app.api.v1.jobs import router as jobs_router
from app.api.v1.predict import router as predict_router
from app.api.v1.results import router as results_router
from app.api.v1.structure_export import router as structure_export_router
from app.api.v1.subjects import router as subjects_router
from app.api.v1.upload import router as upload_router
from app.api.v1.voice import router as voice_router
from app.auth.router import router as auth_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(auth_router)
api_router.include_router(cases_router)
api_router.include_router(deidentification_router)
api_router.include_router(dicom_router)
api_router.include_router(predict_router)
api_router.include_router(jobs_router)
api_router.include_router(results_router)
# Item 21 and item 22. Registered after results_router: both hang off
# /results/{result_id} and neither shadows an existing path.
api_router.include_router(structure_export_router)
api_router.include_router(interop_router)
api_router.include_router(subjects_router)
api_router.include_router(activity_router)
api_router.include_router(upload_router)
api_router.include_router(voice_router)

