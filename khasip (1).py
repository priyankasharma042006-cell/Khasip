#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# In[3]:


#Load the dataset 
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


# In[6]:


#LOAD 
appts = pd.read_csv("/Users/kajal/Downloads/archive/appointments.csv")
patients = pd.read_csv("/Users/kajal/Downloads/archive/patients.csv")
doctors = pd.read_csv("/Users/kajal/Downloads/archive/doctors.csv")
treats = pd.read_csv("/Users/kajal/Downloads/archive/treatments.csv")
billing = pd.read_csv("/Users/kajal/Downloads/archive/billing.csv")


# In[7]:


appts


# In[8]:


# --- Dates ---
appts['appointment_date'] = pd.to_datetime(appts.get('appointment_date'), errors='coerce')
treats['treatment_date'] = pd.to_datetime(treats.get('treatment_date'), errors='coerce')
billing['bill_date'] = pd.to_datetime(billing.get('bill_date'), errors='coerce')

# --- Normalize status + flags ---
appts['status_norm'] = appts.get('status', '').astype(str).str.lower().str.strip()


# In[9]:


# Join appts -> patients, doctors
adm = appts.merge(patients, on="patient_id", how="left", suffixes=("", "_patient"))
adm = adm.merge(doctors, on="doctor_id", how="left", suffixes=("", "_doctor"))
adm["doctor_name"] = (adm["first_name_doctor"].astype(str) + " " + adm["last_name_doctor"].astype(str)).str.strip()

print(adm)


# In[10]:


# appointments attended/no-show /cancelled flags
def is_attended(s):
    s = str(s).lower()
    return any(k in s for k in ["complete", "attend", "done", "finish"])

def is_noshow(s):
    s = str(s).lower()
    return any(k in s for k in ["no-show", "no show", "missed", "did not attend", "dna"])

def is_cancelled(s):
    s = str(s).lower()
    return "cancel" in s

adm['attended']  = adm['status_norm'].apply(is_attended)
adm['no_show']   = adm['status_norm'].apply(is_noshow)
adm['cancelled'] = adm['status_norm'].apply(is_cancelled)

summary = pd.DataFrame({
    "Attended": [adm["attended"].sum()],
    "No-show": [adm["no_show"].sum()],
    "Cancelled": [adm["cancelled"].sum()]
})

print("\nAppointment Summary by Status:")
print(summary.to_string(index=False))

# Save result to file
summary.to_csv("appointment_status_summary.csv", index=False)


# In[11]:


print('✅ Loaded base tables.', len(appts), len(patients), len(doctors), len(treats), len(billing))


# In[13]:


#Compute patient age at appointment date
if "date_of_birth" in adm.columns:
   dob = pd.to_datetime(adm["date_of_birth"], errors="coerce")
   adm["age"] = ((pd.to_datetime(appts["appointment_date"], errors="coerce") - dob).dt.days / 365.25).round(1)
else:
   adm["age"] = np.nan

# Define age brackets
bins = [0, 18, 30, 45, 60, 75, 90, 120]
labels = ["0–17", "18–29", "30–44", "45–59", "60–74", "75–89", "90+"]

adm["age_bracket"] = pd.cut(adm["age"], bins=bins, labels=labels, right=False)

# Group by age bracket and appointment status
age_status_summary = (
   adm.groupby("age_bracket")[["attended", "no_show", "cancelled"]]
   .sum(numeric_only=True)
   .reset_index()
)

print("\nAppointment Outcomes by Age Bracket:")
print(age_status_summary)


# In[14]:


# Join billing to treatments on treatment_id, then map to appointment_id and aggregate
t_b = treatments_with_billing = pd.merge(treats, billing, on="treatment_id", how="left")
bill_sum = t_b.groupby("appointment_id").agg(
    total_billed=("amount","sum"),
    last_billing_date=("bill_date","max"),
    any_unpaid=("payment_status", lambda s: any(str(x).strip().lower() in {"unpaid","pending","partially paid","failed"} for x in s if pd.notna(x)))
).reset_index()
adm = adm.merge(bill_sum, on="appointment_id", how="left")


# In[15]:


# Join treatments by appointment_id
treats_sorted = treats.sort_values(["appointment_id", "treatment_date"])

# Ensure treatment_date is datetime
treats_sorted["treatment_date"] = pd.to_datetime(treats_sorted["treatment_date"], errors="coerce")

# Get first treatment date, total cost, and number of treatments
first_treat = treats_sorted.groupby("appointment_id").agg(
    first_treatment_date=("treatment_date", "first"),
    total_treatment_cost=("cost", "sum"),
    n_treatments=("treatment_id", "count")
).reset_index()

# Merge with appointments
adm = adm.merge(first_treat, on="appointment_id", how="left")

# --- Calculate treatment timing metrics ---
adm["appointment_date"] = pd.to_datetime(adm["appointment_date"], errors="coerce")
adm["first_treatment_date"] = pd.to_datetime(adm["first_treatment_date"], errors="coerce")

adm["days_appt_to_first_treat"] = (adm["first_treatment_date"] - adm["appointment_date"]).dt.days
adm["treated_same_day"] = adm["days_appt_to_first_treat"] == 0
adm["treated_within_7d"] = adm["days_appt_to_first_treat"] <= 7
adm["treated_within_31d"] = adm["days_appt_to_first_treat"] <= 31

# 👉 Show a preview of the updated data table
print("\nUpdated Appointment–Treatment Metrics:")
print(adm[
    [
        "appointment_id",
        "patient_id",
        "doctor_id",
        "appointment_date",
        "first_treatment_date",
        "days_appt_to_first_treat",
        "treated_same_day",
        "treated_within_7d",
        "treated_within_31d",
    ]
].head(10))


# In[16]:


# Appointment to Billing Duration
adm["appt_to_billing_days"] = (adm["last_billing_date"] - adm["appointment_date"]).dt.days

adm.loc[adm["appt_to_billing_days"] < 0, "appt_to_billing_days"] = np.nan

# Create a flag for those billed within 31 days of appointment
adm["billed_within_31d_from_appt"] = adm["appt_to_billing_days"] <= 31

#Display a preview of this new metric
print("\nUpdated Data Table with Appointment-to-Billing Metrics:")
print(
    adm[
        [
            "appointment_id",
            "patient_id",
            "doctor_id",
            "appointment_date",
            "last_billing_date",
            "appt_to_billing_days",
            "billed_within_31d_from_appt",
        ]
    ].head(10)
)


# In[17]:


#Group By doctor
by_doc = adm.groupby(["doctor_id","doctor_name","specialization"], dropna=False).agg(
    appts=("appointment_id","count"),
    shows=("attended","sum"),
    no_shows=("no_show","sum"),
    cancels=("cancelled","sum"),
    median_wait=("days_appt_to_first_treat","median"),
    pct_treated_31d=("treated_within_31d","mean"),
    total_billed=("total_billed","sum")
).reset_index()
by_doc["pct_treated_31d"] = by_doc["pct_treated_31d"]*100

#Display the doctor summary table
print("\nDoctor-Level Summary:")
print(by_doc.head(10).to_string(index=False))


# In[18]:


#Group By specialisation
by_spec = adm.groupby(["specialization"], dropna=False).agg(
    appts=("appointment_id","count"),
    median_wait=("days_appt_to_first_treat","median"),
    pct_treated_7d=("treated_within_7d","mean"),
    total_billed=("total_billed","sum")
).reset_index().sort_values("median_wait")
by_spec["pct_treated_7d"] = by_spec["pct_treated_7d"]*100

#Display the doctor summary table
print("\Specialization-Level Summary:")
print(by_spec.head(10).to_string(index=False))


# In[19]:


# Monthly trends according to appointments & treatment
adm["appt_month"] = adm["appointment_date"].dt.to_period("M").dt.to_timestamp()
adm["treat_month"] = adm["first_treatment_date"].dt.to_period("M").dt.to_timestamp()
monthly_apps = adm.groupby("appt_month").agg(
    n_appts=("appointment_id","count"),
    show_rate=("attended","mean")
).reset_index()
monthly_apps["show_rate"] = monthly_apps["show_rate"]*100
monthly_treat = adm.dropna(subset=["treat_month"]).groupby("treat_month").agg(
    n_treatments=("appointment_id","count"),
    median_wait=("days_appt_to_first_treat","median")
).reset_index()

#Display the doctor summary table
print("\Monthly trends Summary:")
print(monthly_apps.head(10).to_string(index=False))
print(monthly_treat.head(10).to_string(index=False))


# In[20]:


# 1) Histogram of days from appointment to first treatment
plt.figure()
adm["days_appt_to_first_treat"].dropna().plot(kind="hist", bins=30)
plt.title("Distribution: Days from Appointment to First Treatment")
plt.xlabel("Days")
plt.ylabel("Number of Appointments")
plt.tight_layout()
plt.savefig("fig_wait_hist.png", dpi=150)
plt.show()


# In[21]:


#Doctor appointments per doctor
top_docs = by_doc.sort_values("appts", ascending=False)
plt.figure()
plt.bar(range(len(top_docs)), top_docs["appts"].values)
plt.xticks(range(len(top_docs)), top_docs["doctor_name"].astype(str).values, rotation=45, ha="right")
plt.title("Top Doctors by Appointment Volume")
plt.ylabel("Appointments")
plt.tight_layout()
plt.show()


# In[22]:


#Revenue by specialization
rev_spec = by_spec.sort_values("total_billed", ascending=False).head(15)
plt.figure()
plt.bar(range(len(rev_spec)), rev_spec["total_billed"].values)
plt.xticks(range(len(rev_spec)), rev_spec["specialization"].astype(str).values, rotation=45, ha="right")
plt.title("Total Billed by Specialty")
plt.ylabel("Amount")
plt.tight_layout()
plt.show()


# In[23]:


#Monthly show rate
if len(monthly_apps):
    plt.figure()
    plt.plot(monthly_apps["appt_month"], monthly_apps["show_rate"])
    plt.title("Monthly Appointment Show Rate (%)")
    plt.xlabel("Month")
    plt.ylabel("% Attended")
    plt.tight_layout()
    plt.show()


# In[24]:


#Monthly treatments
if len(monthly_treat):
    plt.figure()
    plt.plot(monthly_treat["treat_month"], monthly_treat["n_treatments"])
    plt.title("Monthly Treatments")
    plt.xlabel("Month")
    plt.ylabel("Number of First Treatments")
    plt.tight_layout()
    plt.show()


# In[25]:


# SIMPLE NO-SHOW PREDICTION

# Target: no_show (True/False). If all False or all True, skip training.
if adm["no_show"].nunique() == 2:
    model_df = adm.copy()
    # Features: patient age, gender, doctor specialization, appointment weekday/hour, reason_for_visit
    model_df["appt_weekday"] = model_df["appointment_date"].dt.weekday
    # parse time into hour
    try:
        times = pd.to_datetime(model_df["appointment_time"], errors="coerce", format="%H:%M")
        model_df["appt_hour"] = times.dt.hour
    except Exception:
        model_df["appt_hour"] = np.nan

    feature_cols_num = ["age","years_experience","appt_weekday","appt_hour"]
    feature_cols_cat = ["gender","specialization","reason_for_visit"]

    existing_cols = [c for c in (feature_cols_num + feature_cols_cat) if c in model_df.columns]
    X = model_df[existing_cols]
    feature_cols_cat = [c for c in feature_cols_cat if c in existing_cols]
    feature_cols_num = [c for c in feature_cols_num if c in existing_cols]
    y = model_df["no_show"].astype(int)

    # Simple imputation
    for c in feature_cols_num:
        if c in model_df.columns:
            model_df[c] = pd.to_numeric(model_df[c], errors="coerce")
            med = model_df[c].median()
            if np.isnan(med):
                med = 0
            model_df[c] = model_df[c].fillna(med)
    for c in feature_cols_cat:
        if c in model_df.columns:
            model_df[c] = model_df[c].astype(str)
            model_df[c] = model_df[c].fillna("Unknown")
    X = model_df[existing_cols]

    # Preprocess: OneHot for categoricals
    pre = ColumnTransformer(
        transformers=[("oh", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat)],
        remainder="passthrough"
    )

    clf = Pipeline(steps=[("pre", pre), ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced"))])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=3)
    cm = confusion_matrix(y_test, y_pred)

    # Print results to console
    print(f"\nNo-show model — Accuracy: {acc:.3f}")
    print("\nClassification report:\n", report)
    print("Confusion matrix:\n", cm)


# In[ ]:




