from __future__ import annotations

import httpx

from src.config import settings


class SlackClient:
    def __init__(self) -> None:
        self.webhook_url = settings.slack_webhook_url
        self.enabled = settings.slack_enabled

    def send_message(self, payload: dict) -> tuple[bool, str]:
        if not self.enabled or not self.webhook_url:
            return False, "Slack integration is disabled or webhook URL is missing."

        try:
            response = httpx.post(self.webhook_url, json=payload, timeout=15.0)
            if response.status_code == 200:
                return True, "ok"
            return False, f"Slack error: {response.status_code} {response.text}"
        except Exception as exc:
            return False, f"Slack request failed: {exc}"