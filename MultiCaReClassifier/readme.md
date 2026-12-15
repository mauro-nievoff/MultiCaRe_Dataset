# MultiCaReClassifier for Medical Image Classification

The MultiCaReClassifier is a model ensemble used for multilabel medical image classification. It includes classes such as:
- image_type: 'radiology', 'pathology', 'endoscopy', 'ophthalmic_imaging', 'medical_photograph', 'electrography', 'chart'.
- image_subtype: 'ultrasound', 'x_ray', 'ct', 'mri', 'h&e', 'immunostaining', 'fundus_photograph', 'ekg', 'eeg', etc.
- radiology_region: 'thorax', 'head', 'abdomen', 'upper_limb', 'lower_limb', etc.
- radiology_view: 'frontal', 'sagittal', 'axial', 'oblique', etc.


1. Download the model from Hugging Face:
```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id='mauro-nievoff/MultiCaReClassifier', local_dir='MultiCaReClassifier')
```

2. Change the directory:
```python
%cd MultiCaReClassifier
```

3. Import the MultiCaReClassifier class:
```python
from pipeline import MultiCaReClassifier
```

4. Get the predictions for a given image folder:
```python
predictions = MultiCaReClassifier(image_folder = '/sample/image/folder/path')
predictions.data.head()
```

Note: the pipeline runs on CPU in half precision, which is slow for large image sets. The [`multiversity`](https://github.com/mauro-nievoff/multiversity) library (used to build new versions of the dataset) runs the same models on a GPU when there is one.

This folder contains:
- The confusion matrices of all the models from the model ensemble can be found in the confusion_matrices folder.
- A notebook with the code used for model training and the training dataset in the model_training folder.
- The pipeline used for label prediction and post-processing.
- A csv file with the metrics per model (accuracy, F1 score, precision and recall)

**Model Training by:** Facundo Roffet

**Data Curation and Postprocessing by:** Mauro Nievas Offidani
