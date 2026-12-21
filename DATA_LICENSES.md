# Data licences

The code of this repository is licensed under the Apache License 2.0 (`LICENSE`).
Data, results, tables and figures produced in this work are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); please cite the article and the repository.
Third-party data keep their own licences.

| Data in the repository | Origin | Licence and attribution |
|---|---|---|
| Beijing/A streams (`experiments/Fesenko_NIOVS_Supplement`, `experiments/NIOVS_Exp10`) | Chen S. (2017). Beijing Multi-Site Air Quality. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data were transformed to standardized streams, packets and masks; delays and outages are simulated. |
| UK AURN PM2.5 series 2024 (`experiments/NIOVS_Exp11/data/uk_*.csv`, `algorithm/data/uk_*.csv`) | Defra, Automatic Urban and Rural Network, https://uk-air.defra.gov.uk/networks/network-info?view=aurn ; RData archive https://uk-air.defra.gov.uk/openair/R_data/ | © Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). |
| US EPA PM2.5 series 2025 (`experiments/NIOVS_Exp11/data/us_*.csv`) and the hil/A streams | US EPA, Air Quality System / AirData, https://aqs.epa.gov/aqsweb/airdata/download_files.html ; hourly archive 88101 for 2025 | Public domain (work of the US Government). |

The reports and results in this repository are not conclusions of the institutions that provided the data.
The download scripts `experiments/NIOVS_Exp11/get_uk.py` and `get_us.py` rebuild the UK and US series from the
providers' archives; providers may update their archives, so use the stored series and checksums for exact reproduction.
