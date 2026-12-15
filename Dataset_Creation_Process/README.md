# Dataset Creation Process

This repository contains sample notebooks to show how the [MultiCaRe Dataset](https://doi.org/10.5281/zenodo.10079369) was created. The code included in them is a simplified version of the actual code used.

Dataset creation consisted in the following steps:
1. [Querying case reports from PubMed](https://github.com/mauro-nievoff/MultiCaRe_Dataset/blob/main/Dataset_Creation_Process/1_How_to_Query_Case_Reports_from_PubMed_using_BioPython.ipynb)
2. [Extracting article metadata and relevant content](https://github.com/mauro-nievoff/MultiCaRe_Dataset/blob/main/Dataset_Creation_Process/2_Data_Extraction_from_PMC's_Case_Reports.ipynb)
3. [Image preprocessing](https://github.com/mauro-nievoff/MultiCaRe_Dataset/blob/main/Dataset_Creation_Process/3_Image_Preprocessing.ipynb)
4. [Turning captions into image labels](https://github.com/mauro-nievoff/MultiCaRe_Dataset/blob/main/Dataset_Creation_Process/4_Turning_Captions_into_Image_Labels.ipynb)

The current versions of the dataset (v3.1 and later) are built with the `MulticareCreator` class of the [`multiversity`](https://github.com/mauro-nievoff/multiversity) library, which runs all these steps end to end. See the [update notebook](https://github.com/mauro-nievoff/multiversity/blob/main/notebooks/update_multicare_dataset.ipynb).
