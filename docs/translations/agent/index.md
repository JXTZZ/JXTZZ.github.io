---
title: Agent 工程实践
description: 八节 Python 实践课，从工具调用、检索与会话状态，到可靠执行、评测和训练数据。
layout: collection
hide: [navigation, toc, footer]
---

<div class="course-hero" markdown>

# Agent 工程实践

<p class="course-subtitle">Agent Engineering / LoTusY 原创课程</p>

会写 Python 函数、读懂字典和 JSON，就可以从第一课开始。前四课让助手查资料、记住用户改动并安全地提交预约。后四课沿着同一条轨迹检查任务结果、训练标签和奖励，最后用一次限时编码检验自己的判断。

<div class="hero-actions" markdown>
[从工具调用开始](lesson1.md){ .md-button .md-button--primary }
[全部课程](../index.md){ .quiet-link }
</div>
</div>

## 学习顺序

每课先读案例，再完成讨论、实验、作业和项目。建议每周安排约 12 小时。使用 Python 3.12，模拟工具无需 API 密钥。第 4 课另需 Web 框架，第 6 课需准备分词器。必做练习无需 GPU。

<div class="course-catalog">

<a class="course-chapter" href="lesson1/"><span class="course-chapter__number">01</span><span class="course-chapter__title">工具调用与 Agent 循环</span></a>

<a class="course-chapter" href="lesson2/"><span class="course-chapter__number">02</span><span class="course-chapter__title">RAG、BM25 与引用</span></a>

<a class="course-chapter" href="lesson3/"><span class="course-chapter__number">03</span><span class="course-chapter__title">多轮状态与上下文</span></a>

<a class="course-chapter" href="lesson4/"><span class="course-chapter__number">04</span><span class="course-chapter__title">API 超时、重试与幂等</span></a>

<a class="course-chapter" href="lesson5/"><span class="course-chapter__number">05</span><span class="course-chapter__title">Agent 评测与受控对照</span></a>

<a class="course-chapter" href="lesson6/"><span class="course-chapter__number">06</span><span class="course-chapter__title">监督微调与训练标签</span></a>

<a class="course-chapter" href="lesson7/"><span class="course-chapter__number">07</span><span class="course-chapter__title">可验证奖励、GRPO 与 DPO</span></a>

<a class="course-chapter" href="lesson8/"><span class="course-chapter__number">08</span><span class="course-chapter__title">限时编码与综合复盘</span></a>

</div>

## 怎样使用配套代码

下载[博客仓库源码](https://github.com/JXTZZ/JXTZZ.github.io)后进入 `docs/translations/agent`，按各课命令进入对应目录。每课附可运行的参考实现，建议复制一份，按题目给出的接口清空待练习函数，依次阅读测试、独立实现、对照参考答案。实验中的库存、预约、日历和模型行为均为模拟数据。
