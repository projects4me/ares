"""Reads the title of the doc a Clio request is about, as the request's agent."""

import logging

from app.services.clio_ports import DocTitleSource
from app.services.clio_work import ClioWork

logger = logging.getLogger(__name__)


async def read_title(titles: DocTitleSource, work: ClioWork) -> str:
    """The doc's title; empty when it can't be read (the work goes on without it)."""
    try:
        return await titles.doc_title(work.request.docId, work.request.agentId) or ""
    except Exception as e:
        logger.info("Clio request %s: no doc title (%s)", work.request.requestId, type(e).__name__)
        return ""
