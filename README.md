<div align="center">

<a href="video-to-text.ipynb"><picture><source media="(max-width: 640px)" srcset=".github/assets/banner-mobile.svg"><img src=".github/assets/banner.svg" width="100%" alt="Video to Text: watches a short clip and writes one sentence about it"></picture></a>

<a href="video-to-text.ipynb"><img src=".github/assets/btn-notebook.svg" width="160" alt="Notebook"></a>
<a href="#results"><img src=".github/assets/btn-results.svg" width="160" alt="Results"></a>
<a href="#limitations-and-next-steps"><img src=".github/assets/btn-next.svg" width="160" alt="Next steps"></a>

A PyTorch model that watches 16 frames of a video and describes them in a sentence, trained on MSR-VTT clips.

<img src="https://img.shields.io/badge/Python-161F2D?style=flat-square&logo=python&logoColor=DCE9F7" height="24" alt="Python"> <img src="https://img.shields.io/badge/PyTorch-161F2D?style=flat-square&logo=pytorch&logoColor=DCE9F7" height="24" alt="PyTorch"> <img src="https://img.shields.io/badge/Jupyter-161F2D?style=flat-square&logo=jupyter&logoColor=DCE9F7" height="24" alt="Jupyter">

</div>

## How it works

<div align="center">

<a href="#how-it-works"><picture><source media="(max-width: 640px)" srcset=".github/assets/flow-mobile.svg"><img src=".github/assets/flow.svg" width="100%" alt="16 frames from an MSR-VTT video go through ResNet-152 for what is in each frame and a 3D CNN for motion, then a transformer decoder writes one sentence in English"></picture></a>

</div>

1. **ResNet-152**, already trained on ImageNet, describes what is in each frame.
2. **A small 3D CNN** in the style of C3D looks at all 16 frames together to capture motion.
3. **A fusion layer** joins the two into one 512-number summary of the clip.
4. **A GPT-style transformer decoder** writes the caption one word piece at a time.

Training combines cross-entropy, for choosing the right next word, with a contrastive loss that pulls each clip closer to its own caption.

## Results

After 5 epochs, on the validation clips:

| Metric | Result |
| :-- | --: |
| Loss | 4.3587 |
| Token accuracy | 34.41% |
| SPICE | 0.0776 |

This is an early baseline from a short training run. Captions are often simple or generic, for example:

> a man is giving a speech
>
> a band is performing a song on stage

<details>
<summary><b>Training settings</b></summary>
<br>

| Setting | Value |
| :-- | :-- |
| Frames per clip | 16 |
| Epochs | 5 |
| Batch size | 8 |
| Learning rate | 1e-4 |
| Embedding size | 512 |
| Decoder | 4 layers, 8 heads |
| Longest caption | 32 tokens |
| Contrastive loss weight | 0.1 |
| Tokenizer | GPT-2, through `tiktoken` |

</details>

## Run it

```bash
git clone https://github.com/vedumeena01/video-to-text-captioning.git
cd video-to-text-captioning
pip install torch torchvision tiktoken numpy pycocoevalcap notebook
```

Open [`video-to-text.ipynb`](video-to-text.ipynb) in Jupyter, Kaggle or Colab with a GPU. The SPICE score also needs Java.

The MSR-VTT data is not included. The notebook expects clips that are already cut into 16 frames, in this layout. Set the two paths near the top of the training cell:

```
data/
├── captions.json
└── clips/
    └── <video id>/clip.npy
```

## Limitations and next steps

- The 3D CNN starts from random weights and stays frozen, so it adds little real motion information. Loading pretrained C3D weights, or training it, is the first thing to try.
- The scores were measured while the decoder was given the correct previous words. Scores for captions written from scratch would be lower.
- Five epochs is short. Longer training and beam search should make the captions more specific.

## License

Released under the [MIT License](LICENSE).

<div align="center">

<a href="https://github.com/vedumeena01"><img src=".github/assets/footer.svg" width="100%" alt="More projects by Vedprakash Meena"></a>

Built by [Vedprakash Meena](https://github.com/vedumeena01) &nbsp;·&nbsp; [Portfolio](https://vedumeena01.github.io) &nbsp;·&nbsp; [LinkedIn](https://linkedin.com/in/vedprakash-meena-58a427309)

</div>
