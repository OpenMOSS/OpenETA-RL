"""CPU smoke test for the evaluation CLI and local stats writer."""

import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from eta_rl.eval.control_v1_plan import canonical_json_sha256, load_eval_manifest
from scripts.eval_control_v1 import main


def test_eval_cli_with_mock_openai(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mcp.server.mcpserver")
    from eta_rl.eval import local_runner

    requests = []

    class MockOpenAI(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((request, self.headers["Authorization"]))
            answer = "pass" if len(requests) == 1 else "fail"
            body = json.dumps({
                "id": "mock-completion", "object": "chat.completion", "created": 0,
                "model": request["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                             "finish_reason": "stop"}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def complete(base_url, model_name, api_key, prompt):
        request = Request(
            f"{base_url}/chat/completions",
            data=json.dumps({"model": model_name, "messages": [{"role": "user", "content": prompt}]}).encode(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with build_opener(ProxyHandler({})).open(request, timeout=3) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    async def run_mock_episode(*, episode_spec, base_url, model_name, api_key, artifacts_root, curobo_rpc_url):
        task = episode_spec["tools_kwargs"]["task"]
        answer = await asyncio.to_thread(complete, base_url, model_name, api_key, task["variant"])
        return {"variant": task["variant"], "harness": episode_spec["harness"], "reward": float(answer == "pass")}

    monkeypatch.setattr(local_runner, "run_single_episode", run_mock_episode)
    manifest, _ = load_eval_manifest("ood72")
    manifest["tasks"] = [dict(manifest["tasks"][0], seeds=[1, 2])]
    manifest["roster_sha256"] = canonical_json_sha256(manifest["tasks"])
    manifest["group_size"] = 2
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    plan_path = tmp_path / "plan.json"
    plan_args = ["--suite", "ood72", "--manifest", str(manifest_path), "--model-name", "mock-model",
                 "--curobo-mode", "false"]

    assert main(["plan", *plan_args, "--out", str(plan_path)]) == 0
    assert json.loads(capsys.readouterr().out)["n_episodes"] == 2
    assert main(["preflight"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    output = tmp_path / "eval"
    with ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAI) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            assert main([
                "run", *plan_args, "--output-dir", str(output),
                "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--api-key", "mock-key",
            ]) == 0
        finally:
            server.shutdown()
            thread.join()

    assert json.loads(capsys.readouterr().out)["execution"]["completed_groups"] == 1
    assert len(requests) == 2
    for request, authorization in requests:
        assert request["model"] == "mock-model"
        assert authorization == "Bearer mock-key"
    assert json.loads((output / "bus/eval_plan.json").read_text()) == json.loads(plan_path.read_text())
    stats = json.loads((output / "bus/stats/local/eval_stats.jsonl").read_text())
    assert stats["finalized"] is True
    assert stats["rewards"] == [1.0, 0.0]

    report, metrics = output / "report.md", output / "metrics.json"
    assert main([
        "score", "--eval-dir", str(output), "--plan", str(plan_path),
        "--out-md", str(report), "--out-json", str(metrics),
    ]) == 0
    result = json.loads(metrics.read_text())
    assert (result["groups"], result["expected_groups"], result["ok"], result["valid"], result["inf"]) == (1, 1, 1, 2, 0)
    assert result["valid_sr"] == 50.0
    assert report.read_text().startswith("# Control V1 Eval Report\n")
    assert "50.00%" in report.read_text()
