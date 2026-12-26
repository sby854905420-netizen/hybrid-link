# Sources and notices

The [baseline guide](baseline/README.md) maps each method to its paper, implementation or project origin. The Single-Prompt baseline was built in this project.

- [HybridLink source license](hybridlink/LICENSE)
- [SXFMR source license](baseline/sxfmr/LICENSE)
- [LinkAlign procedure and pinned upstream source](baseline/linkalign/README.md)
- [AutoLink implementation and adaptation](baseline/autolink/README.md)

Upstream code, model checkpoints and datasets remain subject to their respective terms. Model downloads are resolved from the exact revisions in [model specifications](tool/models.py), [configuration](config.py) and the [experiment protocol](hybridlink/protocol.json). Dataset sources are listed in the [input guide](data/README.md).

The SQL generation module adapts [AV-SQL](https://github.com/pminhtam/AV-SQL/tree/84e276d70b981bd17f0ceada91aba843ee960066) under its [MIT license](SQL%20Generation/LICENSE-AV-SQL).
