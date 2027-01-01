"""Regression tests for first-class upstream proxy configuration."""

import json

import pytest

from chatgpt_web2api.chrome import ChromeProcess
from chatgpt_web2api.config import Config


def test_proxy_server_loads_from_config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"proxy_server": "socks5://127.0.0.1:5556"}))

    cfg = Config.load(str(config_file))

    assert cfg.chrome.proxy_server == "socks5://127.0.0.1:5556"
    assert cfg.to_dict()["proxy_server"] == "socks5://127.0.0.1:5556"


def test_chrome_proxy_environment_overrides_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("W2A_CHROME_PROXY", "http://127.0.0.1:8080")

    cfg = Config.load(None)

    assert cfg.chrome.proxy_server == "http://127.0.0.1:8080"


def test_empty_proxy_environment_disables_proxy(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("W2A_CHROME_PROXY", "")

    cfg = Config()
    cfg.chrome.proxy_server = "socks5://127.0.0.1:5556"
    cfg._apply_env()

    assert cfg.chrome.proxy_server == "socks5://127.0.0.1:5556"


@pytest.mark.asyncio
async def test_chrome_launch_passes_proxy_to_chromium(tmp_path, monkeypatch):
    cfg = Config()
    cfg.chrome.chrome_path = "/usr/bin/chromium"
    cfg.chrome.user_data_dir = str(tmp_path / "profile")
    cfg.chrome.cdp_port = 9222
    cfg.chrome.proxy_server = "socks5://127.0.0.1:5556"

    captured = {}

    class FakeProcess:
        pid = 12345

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr("chatgpt_web2api.chrome.subprocess.Popen", fake_popen)

    chrome = ChromeProcess(cfg)
    await chrome._launch()

    assert "--proxy-server=socks5://127.0.0.1:5556" in captured["args"]
    assert captured["args"][-1] == "https://chatgpt.com"
    assert captured["kwargs"]["stdout"] is not None
