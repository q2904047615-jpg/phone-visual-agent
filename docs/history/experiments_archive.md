# poc/experiments 归档说明（2026-12-14）

`poc/experiments/` 共 58 个文件，已从主线删除，完整保存在 git tag `archive/experiments-20261214`。tag 指向 `70d249f`，是删除前最后一个包含该目录的提交。目录内容：

- 37 个模型探针、候选实现和审计脚本；
- `historical_tests/`：21 个测试文件，120 个测试方法；
- `runtime_restrictions/`：3.2 MB 生成的源码限制索引。

## 为什么删除

- CI 不运行它们，生产代码（`poc/agent`、`web_app.py` 等）也不导入它们。
- 120 个历史测试测的是探针脚本本身，不是生产代码。删除前最后一次运行：40 个失败。原因是缺少只存在于旧机器的 `poc/output` 证据文件，或者生产定义已经变化（报 “Production result definition changed”）。
- 原 README 标为“保留”的 3 个工具：
  - `audit_runtime_restrictions.py`：重新生成源码限制索引，并检查文档链接；
  - `probe_simple_input_contract.py`：用保存的输入样本做隔离验证，带 `--online` 时会把截图发给模型；
  - `probe_explicit_input_focus.py`：复核历史“明确焦点”识别样本，运行时会把截图发给模型。

  三个都只用于复核历史证据，不是运行入口。

## 怎么恢复

只看文件，不改工作区：

```powershell
git show archive/experiments-20261214:poc/experiments/README.md
git archive archive/experiments-20261214 poc/experiments | tar -x -C $env:TEMP\experiments-restore
```

恢复到隔离的临时目录后再用，不要直接放回 `poc/` 当作运行入口。会把截图发给模型的探针，必须先另行获得授权才能运行。
