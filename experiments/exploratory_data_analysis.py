########################################################
########### Exploratory Data Analysis (EDA) ############
########################################################

print("\n\n"+"#" * 60)
print(f"{'#'*10} Exploratory Data Analysis (EDA) {'#'*10}")
print("#" * 60)


import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt2
import seaborn as sns
import seaborn as sns2

# Load dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")


# Display final grade distribution with distribution curve
plt2.figure(figsize=(8, 5))
sns2.histplot(data=df, x="G3", bins=20, kde=True)
plt2.title("Distribution Curve of Student Final Grades")
plt2.xlabel("Final Grade (G3)")
plt2.ylabel("Number of Students")
plt2.show()

# 1. Final grade distribution
plt.figure(figsize=(7, 4))
sns.histplot(df["G3"], bins=20, kde=True)
plt.title("Final Grade Distribution")
plt.show()

# 2. Study time vs final grade
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="studytime", y="G3")
plt.title("Study Time vs Final Grade")
plt.show()

# 3. Previous grades vs final grade
plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x="G2", y="G3")
plt.title("G2 vs G3")
plt.show()


