"""
Real2Sim Studio 前端与本地后端服务自动化测试套件。

验证：
1. 静态页面、CSS（含浅白/暖纸/柔和深灰/静谧墨黑/跟随系统明暗切换）、JS 均可正常加载且零外链 CDN；
2. `/api/overview`, `/api/runs`, `/api/runs/<id>`, `/api/scenes` 返回完整真实运行数据；
3. 图像与 MP4 视频代理支持 HTTP 206 Partial Content 分段拖动；
4. 严格安全边界：任何路径穿越（`..`、`%2e%2e`）、`.env` 读取与越权源码访问均强制返回 403；
5. 在线测试金字塔触发器（`POST /api/tests/run`）能够实时运行 L0 逻辑单测并完整捕获 PASSED 结果。
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request

import pytest

from src.web.provider_registry import ProviderRegistry, infer_model_capabilities, resolve_reasoning_request
from src.web.studio_server import create_studio_server


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def studio_url():
    server, _state = create_studio_server(repo_root=REPO_ROOT, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()


def _http_get(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _http_post_json(url: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_studio_static_assets_and_theme_support(studio_url: str):
    code, _, html_b = _http_get(f"{studio_url}/")
    assert code == 200
    html = html_b.decode("utf-8")
    assert "Real2Sim Studio" in html
    # 确认明暗切换选项齐全（浅白/暖纸/柔和深灰/静谧墨黑/跟随系统）
    for choice in ('data-theme-choice="light"', 'data-theme-choice="paper"', 'data-theme-choice="dim"', 'data-theme-choice="dark"', 'data-theme-choice="auto"'):
        assert choice in html
    # 严禁任何外部 CDN 脚本/样式外链（纯离线本地秒开）
    assert not re.search(r'(?:src|href)\s*=\s*["\']https?://', html, re.IGNORECASE)

    code_css, _, css_b = _http_get(f"{studio_url}/static/studio.css")
    assert code_css == 200
    css = css_b.decode("utf-8")
    assert '[data-theme="light"]' in css
    assert '[data-theme="dark"]' in css
    assert '[data-theme="paper"]' in css

    code_js, _, js_b = _http_get(f"{studio_url}/static/studio.js")
    assert code_js == 200
    assert "applyTheme" in js_b.decode("utf-8")


def test_studio_api_overview_runs_and_scenes(studio_url: str):
    code, _, body = _http_get(f"{studio_url}/api/overview")
    assert code == 200
    ov = json.loads(body.decode("utf-8"))
    assert ov["repo_name"] == REPO_ROOT.name
    assert len(ov["scenes"]) >= 1
    assert "provider_state" in ov

    # 检查实拍 RGB-D 场景可正常访问图片（data/rgbd_scenes 已入库）
    scene0 = ov["scenes"][0]
    assert scene0["rgb_url"].startswith("/api/media/")
    img_code, _, img_bytes = _http_get(f"{studio_url}{scene0['rgb_url']}")
    assert img_code == 200
    assert len(img_bytes) > 5000

    # 若本地存在 outputs/ 运行目录，进一步核验单条运行详情
    if ov["runs"]:
        target_run = next((r for r in ov["runs"] if r.get("has_scorecard")), ov["runs"][0])
        d_code, _, d_body = _http_get(f"{studio_url}/api/runs/{target_run['run_id']}")
        assert d_code == 200
        detail = json.loads(d_body.decode("utf-8"))
        assert detail["summary"]["run_id"] == target_run["run_id"]
        assert detail["prior_images"]["real_rgb_url"] is not None


def test_studio_video_http_206_range_support(studio_url: str):
    code, _, body = _http_get(f"{studio_url}/api/overview")
    ov = json.loads(body.decode("utf-8"))
    if not ov["runs"]:
        pytest.skip("No local outputs/ runs present in clean CI checkout")
    run0 = ov["runs"][0]["run_id"]
    _, _, d_body = _http_get(f"{studio_url}/api/runs/{run0}")
    detail = json.loads(d_body.decode("utf-8"))
    if not detail.get("videos"):
        pytest.skip("No MP4 videos present in outputs/")
    v_url = f"{studio_url}{detail['videos'][0]['url']}"
    r_code, r_hdrs, r_bytes = _http_get(v_url, headers={"Range": "bytes=0-1023"})
    assert r_code == 206
    assert len(r_bytes) == 1024
    assert r_hdrs.get("Content-Range", "").startswith("bytes 0-1023/")


@pytest.mark.parametrize(
    "bad_path",
    [
        "/api/media/../.env",
        "/api/media/%2e%2e/.env",
        "/api/media/.env",
        "/api/media/../.studio_providers.json",
        "/api/media/.studio_providers.json",
        "/api/media/src/web/studio_server.py",
        "/static/../../.env",
        "/static/%2e%2e/%2e%2e/README.md",
    ],
)
def test_studio_security_blocks_traversal_and_secrets(studio_url: str, bad_path: str):
    code, _, _ = _http_get(f"{studio_url}{bad_path}")
    assert code == 403, f"Expected 403 for {bad_path}, got {code}"


def test_studio_live_l0_pytest_trigger(studio_url: str):
    code, res = _http_post_json(f"{studio_url}/api/tests/run", {"suite": "l0"})
    assert code == 200
    assert res.get("ok") is True

    deadline = time.time() + 30.0
    final_job = None
    while time.time() < deadline:
        _, _, raw = _http_get(f"{studio_url}/api/tests")
        data = json.loads(raw.decode("utf-8"))
        job = data.get("job")
        if job and job.get("status") in ("passed", "failed"):
            final_job = job
            break
        time.sleep(0.3)

    assert final_job is not None, "L0 pytest job did not finish within 30s"
    assert final_job["status"] == "passed"
    assert len(final_job["cases"]) >= 4
    assert all(c["result"] == "PASSED" for c in final_job["cases"])


def test_reasoning_effort_capability_mapping_across_model_families():
    # 1. GPT-6.3-Astra: 完整 5 档，且常规轮绝不把 low/medium 反向拉高为 high
    cap_astra = infer_model_capabilities("gpt-6.3-astra", wire_api="responses")
    assert cap_astra["supports_reasoning"] is True
    assert cap_astra["effort_levels"] == ["none", "low", "medium", "high", "xhigh"]
    r_med = resolve_reasoning_request("gpt-6.3-astra", "medium", wire_api="responses", is_routine_turn=True)
    assert r_med["effective_effort"] == "medium"
    assert r_med["responses_reasoning"] == {"effort": "medium", "summary": "auto"}
    r_none = resolve_reasoning_request("gpt-6.3-astra", "none", wire_api="responses")
    assert r_none["effective_effort"] == "none"
    assert r_none["responses_reasoning"] is None
    r_xhigh_routine = resolve_reasoning_request("gpt-6.3-astra", "xhigh", wire_api="responses", is_routine_turn=True)
    assert r_xhigh_routine["effective_effort"] == "high"

    # 2. OpenAI o3: xhigh 安全钳制到 high
    r_o3 = resolve_reasoning_request("o3", "xhigh", wire_api="responses")
    assert r_o3["effective_effort"] == "high"
    assert r_o3["clamped_from"] == "xhigh"

    # 3. Claude 4.5 思考预算映射
    r_claude = resolve_reasoning_request("claude-sonnet-4-5", "max", wire_api="chat_completions")
    assert r_claude["effective_effort"] == "max"
    assert r_claude["thinking_budget_tokens"] == 32768

    # 4. Gemini 2.5 Pro 思考档位
    cap_gem = infer_model_capabilities("gemini-2.5-pro", wire_api="chat_completions")
    assert cap_gem["effort_levels"] == ["minimal", "low", "medium", "high"]

    # 5. DeepSeek-Reasoner 原生推理不传非法 effort
    r_ds = resolve_reasoning_request("deepseek-reasoner", "xhigh", wire_api="chat_completions")
    assert r_ds["effective_effort"] == "auto"
    assert r_ds["responses_reasoning"] is None

    # 6. 标准非思考模型自动省略 reasoning
    r_4o = resolve_reasoning_request("gpt-4o", "xhigh", wire_api="responses")
    assert r_4o["effective_effort"] == "none"
    assert r_4o["responses_reasoning"] is None


def test_provider_registry_crud_masking_test_and_env_sync(tmp_path: Path):
    # 准备隔离测试仓库 .env 与本地 Mock /v1/models 端点
    (tmp_path / ".env").write_text(
        "# User comment preserved\nLLM_BASE_URL=https://example.invalid/v1\nLLM_API_KEY=sk-init-secret-9999\nLLM_MODEL=gpt-6.3-astra\nLLM_REASONING_EFFORT=xhigh\nOTHER_FLAG=keep_me\n",
        encoding="utf-8",
    )

    class _MockModelsHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path.endswith("/models") and self.headers.get("Authorization") == "Bearer sk-live-mock-12345678":
                body = json.dumps({"data": [{"id": "gpt-6.3-astra"}, {"id": "o3"}, {"id": "gpt-4o"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(401, "Unauthorized")

    mock_srv = HTTPServer(("127.0.0.1", 0), _MockModelsHandler)
    mock_port = mock_srv.server_address[1]
    threading.Thread(target=mock_srv.serve_forever, daemon=True).start()

    try:
        reg = ProviderRegistry(tmp_path)
        pub = reg.get_public_state()
        assert pub["active_provider_id"] == "env_default"
        # 严格校验 API 响应绝不含明文密钥
        assert "sk-init-secret-9999" not in json.dumps(pub)
        assert pub["providers"][0]["has_api_key"] is True
        assert "••••" in pub["providers"][0]["api_key_masked"]

        # 新增自定义供应商并激活
        add_res = reg.upsert_provider(
            {
                "name": "本地测速中转",
                "base_url": f"http://127.0.0.1:{mock_port}",
                "api_key": "sk-live-mock-12345678",
                "wire_api": "responses",
                "models": ["gpt-6.3-astra", "o3", "gpt-4o"],
                "default_model": "o3",
                "default_effort": "xhigh",  # 应自动钳制为 high
            },
            activate=True,
        )
        assert add_res["ok"] is True
        pid = add_res["provider"]["id"]
        assert "sk-live-mock-12345678" not in json.dumps(add_res)
        assert add_res["provider"]["default_effort"] == "high"
        assert add_res["state"]["active_provider_id"] == pid
        assert add_res["state"]["active_model"] == "o3"
        assert add_res["state"]["active_effort"] == "high"

        # 留空 api_key 编辑应保留原密钥
        edit_res = reg.upsert_provider(
            {
                "id": pid,
                "name": "本地测速中转 Pro",
                "base_url": f"http://127.0.0.1:{mock_port}",
                "api_key": "",
                "wire_api": "responses",
                "models": ["gpt-6.3-astra", "o3", "gpt-4o"],
                "default_model": "gpt-4o",
                "default_effort": "high",
            },
            activate=False,
        )
        assert edit_res["ok"] is True
        assert reg.resolve_runtime_config(provider_id=pid)["api_key"] == "sk-live-mock-12345678"

        # 切换到 gpt-4o 自动关闭思考强度
        sel_res = reg.select_active(provider_id=pid, model="gpt-4o")
        assert sel_res["ok"] is True
        assert sel_res["state"]["active_effort"] == "none"

        # 测试连通性与 /models 自动拉取
        test_res = reg.test_provider(pid)
        assert test_res["ok"] is True
        assert test_res["http_status"] == 200
        assert test_res["latency_ms"] >= 0
        assert "gpt-6.3-astra" in test_res["discovered_models"]

        # 同步写入 .env 并验证备份与非相关字段保留
        sync_res = reg.sync_to_dotenv(pid)
        assert sync_res["ok"] is True
        assert (tmp_path / ".env.bak").is_file()
        env_txt = (tmp_path / ".env").read_text(encoding="utf-8")
        assert "OTHER_FLAG=keep_me" in env_txt
        assert "LLM_API_KEY=sk-live-mock-12345678" in env_txt
        assert "LLM_MODEL=gpt-4o" in env_txt

        # 删除后自动切回默认供应商，且不允许删除最后一个
        del1 = reg.delete_provider(pid)
        assert del1["ok"] is True
        assert del1["state"]["active_provider_id"] == "env_default"
        del_last = reg.delete_provider("env_default")
        assert del_last["ok"] is False
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
