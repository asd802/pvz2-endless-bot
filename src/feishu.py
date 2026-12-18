"""飞书纯文本通知模块（基于自定义机器人 Webhook）。

支持纯文本发送、自定义关键词前缀、HMAC-SHA256 签名校验以及同类告警冷却限频，
且日志输出自动脱敏，不泄露 Webhook 地址和签名密钥。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import time
from typing import Dict

import requests

logger = logging.getLogger(__name__)


class FeishuNotifier:
    """飞书自定义机器人纯文本消息发送器。"""

    def __init__(
        self,
        webhook_url: str,
        enabled: bool = True,
        secret: str = "",
        keyword_prefix: str = "[PVZ2无尽]",
        cooldown_sec: int = 60,
        timeout_sec: float = 10.0,
    ) -> None:
        """初始化飞书通知配置。"""
        # 飞书自定义机器人 Webhook 地址
        self.webhook_url = (webhook_url or "").strip()
        # 总开关
        self.enabled = bool(enabled)
        # 飞书机器人签名密钥（未启用签名校验时为空）
        self.secret = (secret or "").strip()
        # 消息前缀（同时兼容飞书“自定义关键词”安全策略）
        self.keyword_prefix = (keyword_prefix or "").strip()
        # 同类 alert_key 的最小发送间隔（秒）
        self.cooldown_sec = max(0, int(cooldown_sec))
        # HTTP 请求超时秒数
        self.timeout_sec = float(timeout_sec)
        # 记录每个 alert_key 上一次成功发送的时间戳，防止异常循环刷屏
        self._last_sent_at: Dict[str, float] = {}

    def send_text(
        self,
        title: str,
        content: str,
        alert_key: str = "",
        force: bool = False,
    ) -> bool:
        """发送纯文本消息到飞书群；返回是否发送成功。"""
        if not self.enabled:
            logger.debug("飞书通知未开启，跳过发送: %s", title)
            return False

        if not self.webhook_url:
            logger.warning("飞书 webhook_url 未配置，无法发送通知: %s", title)
            return False

        # 步骤 1：同类告警冷却去重校验
        now = time.time()
        if alert_key and not force and self.cooldown_sec > 0:
            last_ts = self._last_sent_at.get(alert_key, 0.0)
            if now - last_ts < self.cooldown_sec:
                logger.debug("飞书通知处于冷却期 (key=%s)，跳过重复发送", alert_key)
                return False

        # 步骤 2：拼接前缀与纯文本正文
        prefix = f"{self.keyword_prefix} " if self.keyword_prefix else ""
        now_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
        text = f"{prefix}{title}\n时间: {now_str}\n{content}".strip()

        payload: Dict[str, object] = {
            "msg_type": "text",
            "content": {"text": text},
        }

        # 步骤 3：若配置了飞书签名密钥，按官方文档生成 timestamp + sign
        if self.secret:
            ts_str = str(int(now))
            string_to_sign = f"{ts_str}\n{self.secret}"
            hmac_code = hmac.new(
                string_to_sign.encode("utf-8"),
                digestmod=hashlib.sha256,
            ).digest()
            payload["timestamp"] = ts_str
            payload["sign"] = base64.b64encode(hmac_code).decode("utf-8")

        # 步骤 4：调用飞书 Webhook 并校验返回码（日志不回显完整 Webhook 与密钥）
        try:
            resp = requests.post(self.webhook_url, json=payload, timeout=self.timeout_sec)
            resp.raise_for_status()
            body = resp.json()
            # 飞书新版返回 code=0，旧版返回 StatusCode=0
            code = body.get("code", body.get("StatusCode", -1))
            if code != 0:
                logger.error("飞书返回业务错误: code=%s, msg=%s", code, body.get("msg", body))
                return False
            if alert_key:
                self._last_sent_at[alert_key] = now
            logger.info("飞书纯文本通知已发送: %s", title)
            return True
        except Exception as exc:
            logger.error("发送飞书通知失败: %s", exc)
            return False
