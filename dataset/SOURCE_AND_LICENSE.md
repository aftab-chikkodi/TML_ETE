# Dataset Sources, Licenses, and Attribution

Every audio sample in HelpWord retains its authentic upstream license and attribution. No commercial rights are assumed where upstream licenses restrict commercial usage.

---

## 1. BACHAAO Class — Indian EmoSpeech Command Dataset (v0.1)

- **Repository:** https://github.com/RakshakTeam/emospeech-dataset-v1
- **License:** **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**
- **Commercial Use:** **PROHIBITED** (Non-Commercial restriction). Any derivative models or datasets built with these recordings must retain CC BY-NC-SA 4.0 and credit the original authors.
- **Selected Samples:** 20 recordings (`calm`: 5, `fearful`: 5, `angry`: 5, `different_backgrounds`: 5).
- **Citation:**
  ```bibtex
  @misc{1910.13801,
    Author = {Subham Banga and Ujjwal Upadhyay and Piyush Agarwal and Aniket Sharma and Prerana Mukherjee},
    Title  = {Indian EmoSpeech Command Dataset: A dataset for emotion based speech recognition in the wild},
    Year   = {2019},
    Eprint = {arXiv:1910.13801}
  }
  ```

---

## 2. BACKGROUND Class (Hindi Speech) — Google FLEURS (`hi_in`)

- **Repository:** https://huggingface.co/datasets/google/fleurs (`data/hi_in/dev.tsv`, `data/hi_in/audio/dev.tar.gz`)
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Commercial Use:** Permitted under CC BY 4.0 provided appropriate attribution is preserved.
- **Selected Samples:** 80 Hindi recordings (40 `FEMALE`, 40 `MALE`, 80 distinct sentences), verified by transcript exclusion not to contain `बचाओ`, `बचो`, `मदद`, `bachao`, `bacho`, or `help`.
- **Citation:**
  ```bibtex
  @inproceedings{conneau2023fleurs,
    title     = {FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech},
    author    = {Conneau, Alexis and Ma, Min and Khanuja, Simran and Zhang, Yu and Axelrod, Vera and Dalmia, Siddharth and Riesa, Jason and Rivera, Clara and Bapna, Ankur},
    booktitle = {2022 IEEE Spoken Language Technology Workshop (SLT)},
    year      = {2023}
  }
  ```

---

## 3. BACKGROUND Class (General Speech) — Google Speech Commands (`mini_speech_commands`)

- **Source:** http://download.tensorflow.org/data/mini_speech_commands.zip
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Selected Samples:** 20 non-emergency single-word utterances (`down`, `go`, `left`, `right`, `up`, `yes`) across 20 unique speaker hashes.
- **Citation:** Warden, P. (2018). *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*. arXiv:1804.03209.

---

## 4. NOISE Class — ESC-50: Dataset for Environmental Sound Classification

- **Repository:** https://github.com/karolpiczak/ESC-50
- **License:** **Creative Commons Attribution-NonCommercial 3.0 Unported (CC BY-NC 3.0)** for the full ESC-50 dataset; clips belonging to the **ESC-10** subset are additionally available under **CC BY 3.0**.
- **Commercial Use:** **PROHIBITED** for the full ESC-50 subset due to CC BY-NC 3.0.
- **Selected Samples:** 100 environmental noise clips across 5 subcategories (`traffic`: 20, `household`: 20, `weather`: 20, `public_places`: 20, `miscellaneous`: 20), spanning 100 distinct Freesound `src_file` IDs. Upstream Freesound clip credits are preserved in `dataset/external/esc50/LICENSE`.
- **Citation:**
  ```bibtex
  @inproceedings{piczak2015esc,
    title     = {ESC: Dataset for Environmental Sound Classification},
    author    = {Piczak, Karol J.},
    booktitle = {Proceedings of the 23rd Annual ACM Conference on Multimedia},
    year      = {2015}
  }
  ```
