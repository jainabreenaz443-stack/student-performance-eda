import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# LOAD DATASET
# ==============================

data = pd.read_csv("student-mat.csv", sep=";")

print("========== DATASET OVERVIEW ==========")

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns.tolist())

print("\nData Types:")
print(data.dtypes)

print("\nMissing Values:")
print(data.isnull().sum())

print("\nStatistical Summary:")
print(data.describe())


# ==============================
# DATA CLEANING
# ==============================

print("\n========== DATA CLEANING ==========")

print("\nDuplicate Rows:")
print(data.duplicated().sum())

print("\nTotal Missing Values:")
print(data.isnull().sum().sum())

# Remove duplicate rows
data = data.drop_duplicates()

print("\nDataset after cleaning:")
print(data.shape)


# ==============================
# BASIC ANALYSIS
# ==============================

print("\n========== BASIC ANALYSIS ==========")

print("\nAverage Final Grade (G3):")
print(round(data["G3"].mean(), 2))

print("\nHighest Final Grade:")
print(data["G3"].max())

print("\nLowest Final Grade:")
print(data["G3"].min())


# ==============================
# 1. DISTRIBUTION OF FINAL GRADES
# ==============================

plt.figure(figsize=(9, 5))

plt.hist(
    data["G3"],
    bins=11,
    edgecolor="black"
)

plt.title("Distribution of Final Grades", fontsize=15, fontweight="bold")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("01_final_grade_distribution.png", dpi=300)
plt.show()


# ==============================
# 2. STUDY TIME VS FINAL GRADE
# ==============================

study_grade = data.groupby("studytime")["G3"].mean()

print("\n========== STUDY TIME ANALYSIS ==========")

print("\nAverage Final Grade by Study Time:")
print(study_grade.round(2))

plt.figure(figsize=(9, 5))

bars = plt.bar(
    study_grade.index.astype(str),
    study_grade.values
)

plt.title(
    "Average Final Grade by Study Time",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Study Time")
plt.ylabel("Average Final Grade")
plt.grid(axis="y", alpha=0.3)

# Add values on bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.1,
        f"{height:.2f}",
        ha="center",
        fontweight="bold"
    )

plt.tight_layout()
plt.savefig("02_study_time_vs_grade.png", dpi=300)
plt.show()


# ==============================
# 3. AVERAGE G1, G2 AND G3
# ==============================

grade_averages = data[["G1", "G2", "G3"]].mean()

print("\n========== GRADE ANALYSIS ==========")

print("\nAverage Grades:")
print(grade_averages.round(2))

plt.figure(figsize=(9, 5))

bars = plt.bar(
    grade_averages.index,
    grade_averages.values
)

plt.title(
    "Average Student Grades",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Grade")
plt.ylabel("Average Score")
plt.ylim(0, 12)
plt.grid(axis="y", alpha=0.3)

# Add values
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.1,
        f"{height:.2f}",
        ha="center",
        fontweight="bold"
    )

plt.tight_layout()
plt.savefig("03_average_student_grades.png", dpi=300)
plt.show()


# ==============================
# 4. ABSENCES VS FINAL GRADE
# ==============================

print("\n========== ABSENCE ANALYSIS ==========")

print("\nAverage Final Grade by Absences:")
print(data.groupby("absences")["G3"].mean().round(2))

plt.figure(figsize=(9, 5))

plt.scatter(
    data["absences"],
    data["G3"],
    alpha=0.6
)

plt.title(
    "Absences vs Final Grade",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Number of Absences")
plt.ylabel("Final Grade (G3)")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("04_absences_vs_grade.png", dpi=300)
plt.show()


# ==============================
# 5. CORRELATION HEATMAP
# ==============================

print("\n========== CORRELATION ANALYSIS ==========")

correlation = data.select_dtypes(include="number").corr()

plt.figure(figsize=(12, 9))

plt.imshow(
    correlation,
    cmap="coolwarm",
    aspect="auto",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

# Add correlation values
for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(
            j,
            i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=7
        )

plt.title(
    "Correlation Heatmap",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig("05_correlation_heatmap.png", dpi=300)
plt.show()


# ==============================
# KEY INSIGHTS
# ==============================

print("\n========== KEY INSIGHTS ==========")

print(
    "1. Average Final Grade (G3):",
    round(data["G3"].mean(), 2)
)

print(
    "2. Highest Final Grade:",
    data["G3"].max()
)

print(
    "3. Lowest Final Grade:",
    data["G3"].min()
)

print(
    "4. Average Study Time:",
    round(data["studytime"].mean(), 2)
)

print(
    "5. Average Absences:",
    round(data["absences"].mean(), 2)
)


# ==============================
# FINAL MESSAGE
# ==============================

print("\n========================================")
print("       EDA ANALYSIS COMPLETED")
print("========================================")
print("Graphs have been saved successfully.")
print("Project is ready for final review.")