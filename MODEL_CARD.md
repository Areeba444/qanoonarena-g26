# G26 model card draft

**Base model** Qwen/Qwen3-4B-Instruct-2507  
**Method** QLoRA supervised fine-tuning followed by direct preference optimization  
**Final A2 adapter download link and hash** Archive: G26-final-A2.zip. Adapter hash: 54409a1f1860. See the private submission materials for the download.

The starter builder produced 1,851 SFT examples from the official training split. The Colab run retained 1,715 rows with completion tokens. The proposed DPO dataset has 1,851 pairs before tokenization checks. For answerable prompts, a rejected completion substitutes a citation from another section, preferring the same Act. For abstention prompts, it substitutes an unsupported answer with a corpus citation.

The fixed training seed is 13. SFT uses two epochs, a learning rate of 0.0002, LoRA rank 16, alpha 32, dropout 0.05, and maximum sequence length 2,048. The prepared DPO run uses one epoch, beta 0.1, and a learning rate of 0.00005. See `DEVIATIONS.md` for the training precision, truncation, and released-file overlap.

Before submission, add the confirmed GPU and training time for each stage, the GPU-hours, the SFT loss and DPO reward-margin curves, the real dev scores, and at least three observed failures with error codes.
