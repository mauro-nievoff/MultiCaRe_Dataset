# 🏥 MultiCaRe — A Multimodal Clinical Case Dataset

The [MultiCaRe dataset](https://doi.org/10.5281/zenodo.10079369) is an open-source clinical case dataset for medical image classification and multimodal AI applications, built from PubMed Central open-access case reports.

## 📊 Key Facts

- **417,000+** de-identified clinical cases from **322,000+** PubMed Central case reports
- **1,050,000+** medical images across multiple specialties
- Covers diverse domains including **oncology, cardiology, pathology, surgery**, and more
- Image taxonomy with **140+ classes** organized in a hierarchical structure with logical constraints (mutual exclusivity, subsumption, etc.)
- Open data: the dataset as a whole is **CC BY-NC-SA 4.0**; individual articles and images may have less restrictive licenses (CC BY, CC BY-NC, CC0), recorded per item. The code in this repository is **CC0** (see [LICENSE](LICENSE)).
- **Version 4.0 (January 2027)** adds 4,153 case reports, 5,420 clinical cases and 14,930 images: recent 2026 case reports, and case reports of 2017–2025 that an old limit of 10,000 PubMed results per day had missed
- **Version 3.3 (December 2026)** passed 1 million images (1,035,175): longer case texts where the case continues under other headings, 150,336 images from figures that earlier versions had lost, and articles about groups of patients, animals or no patient left out (their images kept only when they show patients)
- **Version 3.2 (December 2026)** added 225,363 articles, 290,231 clinical cases and 670,234 images from case reports published in 2005–2025 that earlier versions had missed

---

## 🗂️ Dataset Structure

The dataset contains the following data elements:

![MultiCaRe data elements](https://github.com/user-attachments/assets/2c3f4009-dbca-4fe6-b3f0-ddbc58783cdf)

---

## ✅ Create Your Own Custom Subset

The [`multiversity`](https://github.com/mauro-nievoff/multiversity) Python library lets you create customized subsets of MultiCaRe based on filters like patient demographics, clinical keywords, image labels, and more.

### Installation

```bash
pip install git+https://github.com/mauro-nievoff/multiversity
```

> Please install from GitHub as above until the latest version is on PyPI: `pip install multiversity` currently gives 2.0.8, which cannot download the dataset from Zenodo (Zenodo no longer serves the whole record as one archive).

### Basic Usage

```python
from multiversity.multicare_dataset import MedicalDatasetCreator

# Load the dataset: the first run downloads the data files from Zenodo (about 1.7 GB).
# Images are fetched when you create a subset, only those it needs (images='all' downloads all of them, about 27 GB).
mdc = MedicalDatasetCreator(directory='medical_datasets')

# Define filters
filters = [
    {'field': 'min_age', 'string_list': ['18']},
    {'field': 'gender', 'string_list': ['Male']},
    {'field': 'case_strings', 'string_list': ['tumor', 'cancer', 'carcinoma'], 'operator': 'any'},
    {'field': 'caption', 'string_list': ['metastasis', 'tumor', 'mass'], 'operator': 'any'},
    {'field': 'label', 'string_list': ['mri', 'head']}
]

# Create dataset (multimodal, text, image, or case_series)
mdc.create_dataset(
    dataset_name='male_brain_tumor_dataset',
    filter_list=filters,
    dataset_type='multimodal'
)
```

➡️ For full library documentation, visit the [`multiversity` repository](https://github.com/mauro-nievoff/multiversity).

---

## 🔍 Exploring the Data

```python
mdc.display_example()
```

This will render a sample case with its clinical narrative, image, image labels, and citation metadata.

---

## 📁 Repository Contents

| Folder | Description |
|---|---|
| `Dataset_Creation_Process/` | Notebooks detailing how the dataset was built |
| `Demos/` | Example notebooks for creating subsets and classification datasets |
| `MultiCaReClassifier/` | Classification model trained on MultiCaRe |
| `MultiCaRe_Taxonomy/` | The full image taxonomy (140+ classes) |

---

## 💡 Useful Resources

1. 📄 [Data Article (MDPI Data)](https://doi.org/10.3390/data10080123) — Full description of the dataset
2. 🗄️ [Dataset on Zenodo](https://doi.org/10.5281/zenodo.10079369) — Download the data
3. 📓 [Subset creation demo](https://github.com/mauro-nievoff/MultiCaRe_Dataset/blob/main/Demos/customized_subset_creation.ipynb)
4. 🖼️ [Image classification demo](https://github.com/mauro-nievoff/MultiCaRe_Dataset/blob/main/Demos/create_image_classification_datasets.ipynb)
5. 🏷️ [MultiCaRe Taxonomy](https://github.com/mauro-nievoff/MultiCaRe_Dataset/tree/main/MultiCaRe_Taxonomy)

---

## 📦 Legacy Code

If you need to work with MultiCaRe v1.0:

```python
from multiversity.multicare_v1 import *
```

---

## 🤓 How to Cite

If you use MultiCaRe in your work, please cite:

**Data Article:**
```bibtex
Nievas Offidani, M., Roffet, F., González Galtier, M. C., Massiris, M., & Delrieux, C. (2025).
An Open-Source Clinical Case Dataset for Medical Image Classification and Multimodal AI Applications.
Data, 10(8), 123. https://doi.org/10.3390/data10080123
```

**Dataset (Zenodo v4.0):**
```bibtex
Nievas Offidani, M. (2027). MultiCaRe: An open-source clinical case dataset for medical image
classification and multimodal AI applications (version 4.0) [Data set].
Zenodo. https://doi.org/10.5281/zenodo.10079369
```

The DOI above always resolves to the latest version; each version also has its own DOI on its Zenodo page.

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

If you find this project useful, please consider giving it a ⭐ — it helps a lot with visibility.

For questions or collaborations, reach out on [LinkedIn](https://www.linkedin.com/in/mauronievasoffidani/).
