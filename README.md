# Machine-Learning-Assisted Analysis and Optimization of a 5G Sub-6-GHz MIMO Antenna

## 📌 Project Overview

This project focuses on designing and analysing a two-element 5G Sub-6-GHz Multiple-Input Multiple-Output (MIMO) antenna using Ansys HFSS and improving antenna performance analysis through Machine Learning.

A multi-output Random Forest Regression model is developed to predict four antenna scattering parameters (S-parameters): S11, S22, S21 and S12, using patch length and frequency as input features.

The model predictions are evaluated against HFSS simulation results to analyse antenna performance and identify suitable antenna dimensions.

## 🎯 Objectives

- Design a two-element rectangular microstrip patch MIMO antenna using Ansys HFSS.
- Analyse antenna performance by varying patch length and frequency.
- Generate a dataset containing four S-parameters.
- Develop a multi-output Random Forest regression model.
- Evaluate prediction performance using MAE, RMSE and R².
- Compare Machine Learning predictions with HFSS simulation results.

## 🛠️ Technologies Used

- **Ansys HFSS:** Antenna design and electromagnetic simulation.
- **Python:** Data processing and model development.
- **NumPy:** Numerical computations.
- **Pandas:** Dataset processing.
- **Scikit-learn:** Random Forest regression.
- **Matplotlib:** Data visualization.
- **Joblib:** Saving and loading the trained model.
- **CSV:** Storing simulation datasets.

## 📡 Antenna Specifications

| Parameter | Specification |
|---|---|
| Antenna Type | Two-element MIMO |
| Design | Rectangular Microstrip Patch |
| Operating Frequency | 3.5 GHz |
| Frequency Sweep | 3.0–4.2 GHz |
| Substrate Material | FR4 |
| Substrate Dimensions | 95 × 50 × 1.6 mm |
| Number of Ports | 2 |
| Patch Length Range | 18.5–21.5 mm |
| Number of Configurations | 14 |
| Frequency Samples | 25 |
| Dataset Size | 350 records |

## ⚙️ Project Methodology

1. **Antenna Design:** Design a two-element MIMO antenna using Ansys HFSS.
2. **Parametric Simulation:** Vary patch length and perform frequency sweeps.
3. **Data Extraction:** Extract S11, S22, S21 and S12 from HFSS.
4. **Dataset Preparation:** Combine simulation outputs into a dataset containing 350 records.
5. **Model Development:** Train a multi-output Random Forest regression model using patch length and frequency.
6. **Model Evaluation:** Evaluate predictions using MAE, RMSE and R².
7. **Performance Comparison:** Compare model predictions with HFSS simulation results.

## 📊 Machine Learning Model

**Algorithm:** Multi-Output Random Forest Regression

**Input Features:**
- Patch Length (mm)
- Frequency (GHz)

**Output Parameters:**
- **S11:** Reflection coefficient at Port 1.
- **S22:** Reflection coefficient at Port 2.
- **S21:** Coupling from Port 1 to Port 2.
- **S12:** Coupling from Port 2 to Port 1.

The Random Forest model combines predictions from multiple decision trees to estimate all four S-parameters simultaneously.

## 📈 Model Performance

The model was evaluated using a geometry-wise grouped test split, where four complete patch-length configurations were held out for testing.

| S-Parameter | MAE (dB) | RMSE (dB) | R² |
|---|---:|---:|---:|
| S11 | 0.6455 | 1.1575 | 0.8674 |
| S22 | 0.6558 | 1.1502 | 0.8657 |
| S21 | 1.2091 | 1.3620 | 0.9710 |
| S12 | 1.2091 | 1.3620 | 0.9710 |

**Observation:** The model achieved stronger prediction performance for coupling parameters (S21 and S12) compared with reflection parameters (S11 and S22).

## 🔬 HFSS Simulation Comparison

The following antenna configurations were compared at 3.5 GHz.

| Parameter | 20.0 mm | 19.9 mm |
|---|---:|---:|
| S11 | -13.0768 dB | -12.9601 dB |
| S22 | -12.9924 dB | -13.1677 dB |
| S21 | -21.0619 dB | -21.0200 dB |
| S12 | -21.0619 dB | -21.0200 dB |

Both configurations satisfy the commonly used -10 dB reflection criterion.

## 🌟 Key Contributions

- Integration of electromagnetic antenna simulation with Machine Learning.
- Multi-output prediction of four S-parameters using Random Forest regression.
- Evaluation of model generalization on unseen patch-length configurations.
- Comparison of predicted antenna responses with HFSS simulation results.
- Data-driven support for antenna design exploration.

## ⚠️ Limitations

- The model is trained using simulated HFSS data.
- Predictions are limited to the antenna configuration and parameter ranges represented in the dataset.
- Physical antenna fabrication and experimental validation have not been performed.
- Machine Learning supports design exploration but does not replace HFSS electromagnetic verification.

## 🔮 Future Enhancements

- Explore additional antenna geometry parameters.
- Compare Random Forest with XGBoost, SVR and neural network models.
- Develop an interactive Streamlit dashboard for S-parameter prediction.
- Extend the approach to larger MIMO antenna configurations.
- Validate the antenna through fabrication and experimental measurements.

## 👩‍💻 Author

**[Manali Kulkarni]**

Electronics and Communication Engineering

## 📄 License

This project is distributed under the MIT License, subject to the permissions for included project assets and dependencies.
