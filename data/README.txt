SAFECOMMUNITY | Synthetic dataset v1.0
Researcher: Lawrence C. Resomadero
Proposed research locale: Rosario, Agusan del Sur
All records are simulated for Capstone 1 prototype testing. No records came from police or barangay offices, Kaggle, or real incidents. AREA-01 through AREA-12 are fictional codes, not actual barangays or neighborhoods. No real location coordinates or personal information are included.

FILES AND KEYS
crime_incidents.csv: 1,500 fictional incidents, unique incident_id.
area_monthly_summary.csv: 432 fictional area-month combinations (12 areas x 36 months, Jan 2023-Dec 2025), including zero-count months. Unique key: area_code + incident_month.
area_profiles.csv: 12 area-level summaries across all 36 months. Unique key: area_code. Shares are fractions of the area's recorded total; counts and means are descriptive.
Crime types: Theft, Robbery, Physical injuries, Fraud, Property damage, Other offenses. case_status is simulated administrative status, not a legal finding. reporting_source and data_status indicate simulation.

K-MEANS PROTOTYPE
For enough observations, use area_monthly_summary.csv with six crime-type count columns as numerical features. Each row is one area-month. Standardize numerical features; test k=2 through 6 with fixed random_state, silhouette score, Davies-Bouldin index and stability checks. Exclude IDs, month, data status and total_incidents from the feature matrix (total duplicates the six counts). Interpret clusters using original counts and report cluster sizes, including zero-count periods. For area-only profiles, the 12 rows are too few for robust conclusions; use them primarily for descriptive summaries. Do not cluster individual residents or interpret a cluster as a risk score. The generator intentionally introduced different fictional category mixtures, so synthetic clusters only test software, not actual crime patterns.

LOCAL DATA COLLECTION
Replace with authorized, de-identified records aggregated by area and month; harmonize categories and deduplicate records across reporting sources. Distinguish zero reported incidents from missing coverage. Real crime reporting is incomplete and affected by reporting/recording practices. For public display suppress small cells or combine categories/periods; do not expose victim identities, exact addresses, or sensitive operational details. No individual prediction, automated investigation or targeting.
