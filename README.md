# Spatial Lexical Bias

Code and data for the EMNLP 2026 paper
**"Mechanistic Diagnostics of Spatial Lexical Bias in Multimodal Large Language Model Spatial Reasoning"**.

> Initial release. Contents are being uploaded incrementally.

## Release status

- [x] Blender rendering scripts for the four controlled synthetic datasets (`rendering/`)
- [ ] Dataset annotations and metadata
- [ ] Rendered images
- [ ] Evaluation and analysis code

## Rendering the synthetic datasets

Each dataset contains 500 paired scenes x 4 relations (left / right / front /
behind) = 2,000 images at 336x336, rendered with Blender's Cycles engine.

```bash
# Sphere-Cube Raw
blender -b -P rendering/generator_cube_sphere_paired_counterfactual.py -- --num_scenes 500
# Sphere-Dog Raw
blender -b -P rendering/generator_dog_sphere_paired_counterfactual.py -- --num_scenes 500
# Sphere-Dog Outdoor
blender -b -P rendering/generator_dog_sphere_paired_counterfactual.py -- --outdoor --num_scenes 500
# Pyramid-Torus Outdoor (DPO training source)
blender -b -P rendering/generator_pyramid_torus_paired_counterfactual.py -- --num_scenes 500
```

Outputs are written to `output/<dataset>/` as `images/` plus a `track_info.csv`.

### Assets

Download the following into `assets/` before rendering the dog / outdoor sets:

| File | Source | License |
|---|---|---|
| `Doge.glb` | [Shiba Inu by Pat Siefring (Poly Pizza)](https://poly.pizza/m/1sr1MDt9db5) | CC BY 3.0 |
| `delta_2_4k.exr` | [Poly Haven: Delta 2](https://polyhaven.com/a/delta_2) | CC0 |
| `rocky_terrain_02_4k.blend/` | [Poly Haven: Rocky Terrain 02](https://polyhaven.com/a/rocky_terrain_02) (the .blend bundle with its `textures/`) | CC0 |

Rendered images that contain the dog model inherit the CC BY 3.0 attribution
to Pat Siefring.

## Citation

```bibtex
@inproceedings{ma2026spatial,
  title     = {Mechanistic Diagnostics of Spatial Lexical Bias in Multimodal Large Language Model Spatial Reasoning},
  author    = {Chuang Ma and Qianying Liu and Tomoyuki Obuchi and Fei Cheng and Wang Yang and Sudong Cai and Shuyuan Zheng and Akiko Aizawa and Sadao Kurohashi},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026}
}
```

## License

To be finalized (code: MIT; released data: CC BY 4.0). Third-party assets keep
their own licenses (see the table above).
