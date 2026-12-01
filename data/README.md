# Data

The experiments use the public StoreNet dataset (one-minute data from an energy community in Dingle, Ireland):

- Dataset: Trivedi et al., *Comprehensive dataset on electrical load profiles for energy community in Ireland*, figshare, https://doi.org/10.6084/m9.figshare.c.6829134
- Data descriptor: Trivedi et al., *Scientific Data* 11, 621 (2024), https://doi.org/10.1038/s41597-024-03454-2

The data are not redistributed here. Download the collection and place these files in this folder
(or point the `DCAI_DATA` environment variable to the folder that contains them):

```
H1_W.csv  H2_W.csv  ...  H10_W.csv   # one-minute power files of households H1-H10
weather.csv                          # one-minute weather file
```

Date formats differ between the files: the power files use month/day/year and the weather file uses
day/month/year. `common.py` parses both with explicit formats; do not rely on automatic date inference.
