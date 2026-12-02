"""Answer standard shipping-fee questions by quoting the retrieved policy section."""

import json
import re

from app.agent.rag.evidence import attach_knowledge_evidence
from app.config.settings import settings
from app.multi_agent.workflow import call_scoped_tool
from app.schemas.response import CustomerServiceResponse, IntentType, QualityReview, TaskOutcome


# Match the entire question. Personal orders, returns, exceptions and extra
# requests still need the specialist to interpret their scope.
_STANDARD_FEE = re.compile(
    r"(?:请问|咨询一下|(?:请)?(?:查一下|查询)(?:配送政策|运费规则))?"
    r"(?:(?:普通)?非会员)?(?:在?非偏远地区)?(?:(?:购买|买)(?:普通)?小件(?:商品)?)?"
    r"(?:普通|一般)?(?:单笔)?(?:订单|下单|购买)?"
    r"(?:(?:金额)?(?:要|需)?(?:满|达到)?多少(?:钱|元)?(?:才能|才|就|可以|能)?(?:包邮|免运费|免邮)"
    r"|(?:包邮|免邮)(?:的)?(?:门槛|条件)(?:是)?多少(?:钱|元)?)"
    r"[呢吗]?(?:不满(?:门槛)?时?(?:要|会)?(?:收取|收|支付|付)?多少(?:钱|元)?的?(?:基础)?(?:运费|邮费)?)?"
    r"[呢吗]?(?:请引用(?:配送)?政策)?"
)


def is_standard_shipping_question(text: str) -> bool:
    if len(text) > 150:
        return False
    return bool(_STANDARD_FEE.fullmatch(re.sub(r"[\s，,。.?？!！、]", "", text)))


def _quoted_section(hits):
    """Only quote a complete, current local section also returned by the tool."""
    # The MCP process can import wiki_runtime before the orchestration package.
    from app.agent.wiki_runtime import current_sources

    if not isinstance(hits, list):
        return None
    try:
        sections = [chunk for chunk in current_sources().values()
                    if chunk.doc == "配送说明" and re.fullmatch(r"(?:[一二三四五六七八九十]+、)?运费规则", chunk.section)]
    except (OSError, ValueError):
        return None
    if len(sections) != 1:
        return None
    section = sections[0]
    matches = [hit for hit in hits if isinstance(hit, dict) and hit.get("chunk_id") == section.chunk_id]
    if len(matches) != 1:
        return None
    hit = matches[0]
    if any(hit.get(key) != getattr(section, key) for key in (
        "doc", "section", "policy_id", "version", "status", "text", "effective_from", "effective_to", "source_url",
    )):
        return None
    _, _, body = section.text.partition("\n")
    if not re.search(r"(?m)^- \*\*包邮门槛\*\*[：:].*(?:基础运费|基础邮费)", body):
        return None
    lines = [line.removeprefix("- ").replace("**", "") for line in body.splitlines() if line.strip()]
    return hit, "\n".join(lines)


def read_shipping_policy(agents, confidence):
    data, trace = call_scoped_tool(agents, "presale", "search_knowledge", {
        "query": "普通订单配送运费规则，包邮门槛及基础运费", "top_k": 3,
    })
    quote = _quoted_section(data.get("results")) if data["success"] else None
    if quote is None:
        return None  # Other policy formats and unavailable tools follow normal specialist handling.
    hit, body = quote
    # Preserve only the original that was used, with its retrieval provenance.
    trace[-1]["content"] = json.dumps({
        "success": True, "provider": data.get("provider"), "index_version": data.get("index_version"),
        "wiki_fallback_reason": data.get("wiki_fallback_reason"), "results": [hit],
    }, ensure_ascii=False)
    title = "演示资料《配送说明》" if hit["status"] == "demo" else "《配送说明》"
    response = CustomerServiceResponse(
        intent=IntentType.POLICY_CONSULT, confidence=confidence, reply=f"{title}的运费规则如下。\n{body}",
        task_outcomes=[TaskOutcome(label="运费规则", agent="presale", status="verified")],
        quality_review=QualityReview(
            status="disabled" if settings.multi_agent_review_mode == "off" else "skipped",
            mode=settings.multi_agent_review_mode, reason_code="VERIFIED_SHIPPING_POLICY",
            facts_only=True, evidence_count=1,
        ),
    )
    return attach_knowledge_evidence(response, trace), trace
