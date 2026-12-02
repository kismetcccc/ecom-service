"""端到端测试：验证第 8 期 Skill 可复用能力模块。

测试场景：
1. Skill 发现 — SkillManager 扫描并解析 SKILL.md frontmatter
2. Skill catalog 生成 — 技能目录文本可注入 system prompt
3. load_skill 工具 — 加载完整技能指令（成功）
4. load_skill 工具 — 未知技能（返回错误和可用列表）
5. Skill 关闭开关 — skills_enabled=False 时技能系统不启用
6. SKILL.md body 延迟加载 — 初始化后 body 未读取
7. Agent 端到端 — skill catalog 注入 prompt，Agent 能调用 load_skill

离线运行：python -m pytest tests/test_skills.py
在线运行：python -m pytest tests/test_skills.py -m live_model
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent.skills import SkillManager  # noqa: E402
from app.agent.tools.skill_tool import load_skill, set_skill_manager  # noqa: E402

def _ok(msg: str):
    print(f"  ✅ {msg}")


def _fail(msg: str):
    print(f"  ❌ {msg}")
    sys.exit(1)


# ---------- 测试 1：Skill 发现 ----------
def test_skill_discovery():
    print("\n[1/7] Skill 发现测试")
    sm = SkillManager(skills_dir=str(ROOT / "app" / "agent" / "skills" / "definitions"), enabled=True)

    if sm.skill_count >= 3:
        _ok(f"发现 {sm.skill_count} 个技能")
    else:
        _fail(f"预期至少 3 个技能，实际 {sm.skill_count}")

    expected = {"process-return", "track-order", "product-recommend"}
    actual = set(sm.skill_names)
    if expected.issubset(actual):
        _ok(f"包含所有预期技能: {sorted(expected)}")
    else:
        _fail(f"缺少技能: {expected - actual}")


# ---------- 测试 2：Catalog 生成 ----------
def test_catalog_generation():
    print("\n[2/7] Skill catalog 生成测试")
    sm = SkillManager(skills_dir=str(ROOT / "app" / "agent" / "skills" / "definitions"), enabled=True)

    catalog = sm.get_catalog()
    if len(catalog) >= 3:
        _ok(f"catalog 包含 {len(catalog)} 个条目")
    else:
        _fail(f"catalog 条目不足: {len(catalog)}")

    for entry in catalog:
        if "name" in entry and "description" in entry and entry["description"]:
            _ok(f"  {entry['name']}: {entry['description'][:50]}...")
        else:
            _fail(f"catalog 条目缺少 name/description: {entry}")

    prompt_text = sm.build_catalog_prompt()
    if "可用技能" in prompt_text and "load_skill" in prompt_text:
        _ok("catalog prompt 包含使用说明")
    else:
        _fail("catalog prompt 格式不正确")


# ---------- 测试 3：load_skill 成功 ----------
def test_load_skill_success():
    print("\n[3/7] load_skill 工具测试（成功）")
    sm = SkillManager(skills_dir=str(ROOT / "app" / "agent" / "skills" / "definitions"), enabled=True)
    set_skill_manager(sm)

    result = load_skill("process-return")
    if result.get("success"):
        _ok("成功加载 process-return 技能")
    else:
        _fail(f"加载失败: {result}")

    assert result["skill_name"] == "process-return"
    required_tools = {"query_order", "list_user_orders", "search_knowledge", "get_return_eligibility"}
    assert required_tools.issubset(result["required_tools"])
    instructions = result["instructions"]
    assert "get_return_eligibility" in instructions
    assert "页面确认" in instructions
    assert "查询申请结果" in instructions

    result2 = load_skill("track-order")
    if result2.get("success") and "物流" in result2.get("instructions", ""):
        _ok("成功加载 track-order 技能")
    else:
        _fail(f"track-order 加载失败: {result2}")

    result3 = load_skill("product-recommend")
    if result3.get("success") and "推荐" in result3.get("instructions", ""):
        _ok("成功加载 product-recommend 技能")
    else:
        _fail(f"product-recommend 加载失败: {result3}")


# ---------- 测试 4：load_skill 未知技能 ----------
def test_load_skill_unknown():
    print("\n[4/7] load_skill 工具测试（未知技能）")
    sm = SkillManager(skills_dir=str(ROOT / "app" / "agent" / "skills" / "definitions"), enabled=True)
    set_skill_manager(sm)

    result = load_skill("nonexistent-skill")
    if not result.get("success"):
        _ok("正确返回错误")
    else:
        _fail("应该返回错误但返回了成功")

    if "可用技能" in result.get("error", "") or "未找到" in result.get("error", ""):
        _ok(f"错误信息: {result['error']}")
    else:
        _fail(f"错误信息格式不正确: {result.get('error')}")


# ---------- 测试 5：Skills 关闭 ----------
def test_skills_disabled():
    print("\n[5/7] Skill 关闭开关测试")
    sm = SkillManager(skills_dir=str(ROOT / "app" / "agent" / "skills" / "definitions"), enabled=False)

    if sm.skill_count == 0:
        _ok("enabled=False 时不加载技能")
    else:
        _fail(f"enabled=False 但加载了 {sm.skill_count} 个技能")

    prompt = sm.build_catalog_prompt()
    if prompt == "":
        _ok("disabled 时 catalog prompt 为空")
    else:
        _fail("disabled 时 catalog prompt 不为空")

    set_skill_manager(sm)
    result = load_skill("process-return")
    if not result.get("success") and "未启用" in result.get("error", ""):
        _ok("disabled 时 load_skill 返回未启用错误")
    else:
        _fail(f"disabled 时 load_skill 行为异常: {result}")


# ---------- 测试 6：延迟加载 ----------
def test_lazy_loading():
    print("\n[6/7] SKILL.md body 延迟加载测试")
    sm = SkillManager(skills_dir=str(ROOT / "app" / "agent" / "skills" / "definitions"), enabled=True)

    skill = sm._skills.get("process-return")
    if skill is None:
        _fail("process-return 技能不存在")

    if not skill._body_loaded:
        _ok("初始化后 body 未加载（延迟加载）")
    else:
        _fail("初始化后 body 已加载（应延迟）")

    body = skill.load_body()
    if skill._body_loaded and len(body) > 100:
        _ok(f"调用 load_body 后成功加载（{len(body)} 字符）")
    else:
        _fail("load_body 加载失败")


# ---------- 测试 7：Agent 集成 ----------
def test_agent_integration(tmp_path, monkeypatch, script_agent):
    from app.config.settings import settings
    from app.evaluation.dataset import EvalCase
    from app.evaluation.sandbox import Sandbox

    monkeypatch.setattr(settings, "skills_enabled", True)
    script_agent("请在页面核对退款信息。", "return_request",
                 tool="load_skill", arguments={"skill_name": "process-return"})
    sandbox = Sandbox(tmp_root=str(tmp_path))
    build_agent = sandbox._build_agent

    def build_with_skill_tool(session_path):
        agent = build_agent(session_path)
        system_prompt = agent._build_messages()[0]["content"]
        assert "可用技能" in system_prompt and "process-return" in system_prompt
        execute = agent.tool_manager.execute_tool

        def skill_only(name, arguments):
            if name == "load_skill":
                return execute(name, arguments)
            return json.dumps({"success": False, "error_code": "FIXTURE_MISS"})

        sandbox.tool_executor = skill_only
        return agent

    monkeypatch.setattr(sandbox, "_build_agent", build_with_skill_tool)
    trace = sandbox.run(EvalCase(
        "return_skill", "退货技能", ["我想退鞋。请先加载 process-return 技能，告诉我下一步怎么做。"],
    ))
    assert trace.error is None, trace.error
    assert trace.final_response and trace.final_response.reply.strip()
    loads = [json.loads(obs.result) for obs in trace.tool_observations if obs.name == "load_skill"]
    assert any(row["success"] and row["skill_name"] == "process-return" for row in loads)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
