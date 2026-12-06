"""
Clio router: POST /clio/requests queues an AI request on a doc.

Gaia (core/services/LLM.php) sends each Docassist request it accepted (Gaia Docs D-008).
The answer carries no content: 202 once the request is queued, 422 for an invalid body
and 503 when Clio is off or its queue is full, after which Gaia marks the request failed.
The result reaches the doc through the doc server, and the status through Docassist.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.dependencies import get_clio_runner
from app.schemas.clio import ClioIntakeRequest
from app.services.clio_runner import ClioRunner, Submitted

router = APIRouter(
    prefix="/clio",
    tags=["clio"]
)


@router.post("/requests", status_code=status.HTTP_202_ACCEPTED, response_class=Response)
async def queue_request(request: ClioIntakeRequest,
                        runner: Optional[ClioRunner] = Depends(get_clio_runner)) -> Response:
    """Queue one Docassist request for Clio; a request id already queued is accepted again."""
    submitted = runner.submit(request) if runner else Submitted.NOT_RUNNING
    if submitted == Submitted.NOT_RUNNING:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Clio is off")
    if submitted == Submitted.FULL:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Clio is busy; too many requests are waiting")
    return Response(status_code=status.HTTP_202_ACCEPTED)
