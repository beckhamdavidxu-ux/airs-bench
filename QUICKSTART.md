# AIRS-Bench Agent 快速启动指南（混元 lite 版）

## 第 1 步：获取免费混元 API Key（2 分钟）

1. 打开 https://console.cloud.tencent.com/hunyuan/start
2. 微信扫码登录腾讯云
3. 点击「创建 API Key」
4. 复制 Key（格式：`sk-xxxxx`）

> hunyuan-lite 完全免费，无调用次数限制！

## 第 2 步：运行

```bash
cd /Users/xuxin/Desktop/airs-bench
source .venv/bin/activate

# 设置 Key
export AGENT_API_KEY="sk-你的key"

# 先跑一个任务测试
python agent.py --scaffold oneshot --task MathQuestionAnsweringSVAMPAccuracy

# 跑全部 20 任务 × 3 种脚手架
python agent.py --scaffold oneshot --task all
python agent.py --scaffold greedy --task all --num-drafts 3
python agent.py --scaffold react --task all --max-steps 5
```

## 配置说明

| 配置项 | 值 |
|--------|-----|
| API Base | `https://api.hunyuan.cloud.tencent.com/v1` |
| Model | `hunyuan-lite` |
| 费用 | **完全免费** |
| 调用限制 | **无限制** |
| 兼容格式 | OpenAI SDK |
