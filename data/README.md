# Data

将本地数据放在以下目录中：

- `data/private/`: 私有数据或不适合发布的数据，例如原始采集文件。
- `data/raw/`: 可复现但不提交的原始训练数据。
- `data/processed/`: `datasets.save_to_disk` 生成的缓存数据。

这些目录已加入 `.gitignore`。提交到 GitHub 前，请只保留可公开的数据样例或数据说明。
