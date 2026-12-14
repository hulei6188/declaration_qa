from pathlib import Path


FRONTEND_ROOT = Path("frontend")


def frontend_text() -> str:
    files = [FRONTEND_ROOT / "index.html", *list((FRONTEND_ROOT / "src").rglob("*"))]
    return "\n".join(path.read_text(encoding="utf-8") for path in files if path.is_file())


def test_gov_service_agent_frontend_is_isolated_react_app():
    assert (FRONTEND_ROOT / "index.html").exists()
    assert (FRONTEND_ROOT / "src" / "App.jsx").exists()
    assert (FRONTEND_ROOT / "src" / "components" / "ChatPane.jsx").exists()
    assert (FRONTEND_ROOT / "src" / "styles.css").exists()

    combined = frontend_text()
    assert "/api/agents" not in combined
    assert "/api/declaration-qa" in combined


def test_frontend_exposes_knowledge_chat_without_retired_actions():
    root = FRONTEND_ROOT / "src"
    utils = (root / "utils.js").read_text(encoding="utf-8")
    chat = (root / "components" / "ChatPane.jsx").read_text(encoding="utf-8")
    app = (root / "App.jsx").read_text(encoding="utf-8")

    assert "企业知识库助手" in chat
    assert "/chat/stream" in utils
    assert "/chat/confirm/stream" not in utils
    assert "/application-materials" not in utils
    assert "form_submission" not in utils
    assert "SlotFillingCard" not in chat
    assert "HumanConfirmationCard" not in chat
    assert "onLoadToolTrace" in app
    assert "/knowledge/documents" in utils
    assert "/sessions" in utils
    assert "/feedback" in utils


def test_frontend_tracks_async_index_jobs_without_manual_ingestion():
    utils = (FRONTEND_ROOT / "src" / "utils.js").read_text(encoding="utf-8")
    app = (FRONTEND_ROOT / "src" / "App.jsx").read_text(encoding="utf-8")

    assert "export const INDEX_JOB_MAX_ATTEMPTS = 180" in utils
    assert "for (let i = 0; i < INDEX_JOB_MAX_ATTEMPTS; i++)" in app
    assert "await fetchIndexJob(jobId)" in app
    assert "/knowledge/upload" not in utils
    assert "sync_external_id" in frontend_text()


def test_frontend_displays_empty_tool_results_without_failure_state():
    utils = (FRONTEND_ROOT / "src" / "utils.js").read_text(encoding="utf-8")
    timeline = (FRONTEND_ROOT / "src" / "components" / "ToolCallTimeline.jsx").read_text(encoding="utf-8")
    styles = (FRONTEND_ROOT / "src" / "styles.css").read_text(encoding="utf-8")

    assert "if (status === 'not_found') return 'empty'" in utils
    assert "status: toolTraceStatus(data.ok, data.status)" in utils
    assert "status: toolTraceStatus(call.ok, call.status)" in utils
    assert "if (status === 'empty') return '无记录'" in timeline
    assert ".status-empty .tool-step-icon" in styles


def test_sidebar_collapse_uses_progressive_motion_with_reduced_motion_fallback():
    styles = (FRONTEND_ROOT / "src" / "styles.css").read_text(encoding="utf-8")

    assert "transition: grid-template-columns .28s" in styles
    assert ".workspace.sidebar-collapsed .context-pane.app-sidebar" in styles
    assert "transform: translateX(-100%)" in styles
    assert "@media (prefers-reduced-motion: reduce)" in styles


def test_composer_only_shows_real_streaming_phases():
    app = (FRONTEND_ROOT / "src" / "App.jsx").read_text(encoding="utf-8")
    chat = (FRONTEND_ROOT / "src" / "components" / "ChatPane.jsx").read_text(encoding="utf-8")

    assert "等待输入" not in app + chat
    assert "streamPhaseLabel" in app
    assert "正在连接服务" in app
    assert "正在生成回答" in app
    assert "sendState &&" in chat
