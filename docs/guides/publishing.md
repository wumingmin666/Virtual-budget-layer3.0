# 维护 GitHub Pages、引用和 Releases

[贡献指南](../../CONTRIBUTING.md) · [引用信息](../../CITATION.cff) · [站点源码](../developer-site/README.md)

## 发布前的本地演练

以下命令在**已提交的 Git 工作副本**根目录执行，使用 Python 3.12、Git 和 uv。脚本只在本地构建文件，不调用 GitHub API，不创建标签。若拿到的是解压后的源码，请在独立副本中检查文件并创建本地提交后再演练。目录名每次都要是新的。

```bash
uv sync --locked --extra dev --python 3.12
uv run --no-sync python -m pytest -q
uvx --python 3.12 --with 'setuptools<81' cffconvert@2.0.0 --validate
uvx --from actionlint-py==1.7.12.25 actionlint .github/workflows/*.yml
out=$(mktemp -d)
py=.venv/bin/python
"$py" scripts/build_publication.py --output "$out/pages"
tag=$("$py" -c 'import tomllib; print("v" + tomllib.load(open("pyproject.toml","rb"))["project"]["version"])')
"$py" scripts/build_publication.py --tag "$tag" --output "$out/release"
(cd "$out/release" && sha256sum --check SHA256SUMS)
"$py" -m http.server 8000 --bind 127.0.0.1 --directory "$out"
```

打开 [本机预览](http://127.0.0.1:8000/pages/#arch-experiment-methods)，切换八方法和 Fake，检查主矩阵显示 48 个单元。再打开同级 release 目录中的离线 HTML，检查导航、首个策略示例、字体和交互。结束服务后清理本次临时目录。GitHub 项目站点会有仓库子路径，静态资源应使用相对地址。

更新教程或实验配置后先运行 `python3 docs/developer-site/sync_examples.py` 并审阅生成的 examples.js，连同改动一并提交。构建会重新同步并检查站点与 HEAD 是否一致。离线 HTML 和 ZIP 由脚本生成，不提交到源码仓库。

## Pages

仓库上线后，在 Settings → Pages → Build and deployment 中选择 GitHub Actions。确认默认分支名称为 main，若不同请同步修改 [Pages 工作流](../../.github/workflows/pages.yml) 中的分支过滤与条件。确保 github-pages 环境允许该分支部署。首次可从 Actions 手动运行 Developer guide。

main 分支上的文档、实验配置、构建脚本或 Pages 工作流变化会触发构建。部署只上传 build/pages 中的静态文件。构建任务只读，部署任务使用 pages 和 id-token 写权限。PR 仅做构建检查。站点地址以部署任务输出为准。

## 版本与引用

1. 在 pyproject.toml 更新版本，执行 `uv lock` 并核对 uv.lock。
2. 同步 CITATION.cff 的带双引号 version 和 license。默认使用团队署名。项目公开后可补充真实的 repository-code、作者和 ORCID，有已分配的 DOI 和发布日期时再填写。
3. 在干净提交上完成上述演练。标签须与包版本严格一致，例如 `0.3.0.dev0` 对应 `v0.3.0.dev0`。支持三段数字版本和 a、b、rc、.dev 后缀。

## Releases

[Draft release](../../.github/workflows/release.yml) 只响应远程 v 开头的标签。建议限制这类标签的创建权限。普通分支提交、PR 和上述本地命令不会创建 Release。

构建任务运行 CPU 测试、CFF 校验、版本检查和站点导出。仅创建草稿的任务获得 contents 写权限，使用 GitHub 自动提供的 token。该任务核对 SHA256SUMS 并调用 [GitHub CLI](https://cli.github.com/manual/gh_release_create) 检查远端标签、生成说明和创建草稿。开发版和候选版标为预发布，稳定版本也保留草稿供人工审阅。已有同名 Release 时检查现有草稿，不自动覆盖。

| 附件 | 用途 |
|---|---|
| vbl_runtime-版本-py3-none-any.whl | 安装 Python 库 |
| vbl_runtime-版本.tar.gz | Python 源码包，含脚本、配置和许可 |
| VBL-Runtime-Guide.html | 独立离线阅读 |
| VBL-Runtime-Site.zip | 静态站点部署 |
| SHA256SUMS | 校验上述四项文件 |

完整仓库源码可从对应 Git 标签获取。草稿发布前检查说明、版本、附件及校验值。此流程不上传 PyPI、数据集、模型、训练结果或本地配置。GitHub 托管权限和远程发布效果需要仓库上线后再确认。
