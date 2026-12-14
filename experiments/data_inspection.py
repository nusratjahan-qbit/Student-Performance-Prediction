#####################################################
########## Student Performance Prediction ###########
#####################################################
#####################################################
### Lesson 1: Understanding the data using Pandas ###
#####################################################


print("\n\n"+"#" * 60)
print(f"{'#'*11} Understanding the data using Pandas  {'#'*11}")
print("#" * 60)
import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# 1. Display first five records
print("\n"+"=" * 60)
print(f"{'='*10}>>>>> 1.Display first five records <<<<<{'='*10}")
print("=" * 60+"\n")
print(df.head())
print(f"{'*'*70}\n ")

# 2. Display dataset information
print("\n"+"=" * 60)
print(f"{'='*10}>>>>> 2.Display dataset information<<<<<{'='*10}")
print("=" * 60+"\n")
print(df.info())
print(f"{'*'*70}\n ")

# 3. Display number of rows and columns (dimensions)
print("\n"+"=" * 60)
print(f"{'='*10}>>3.Display number of rows and columns<<{'='*10}")
print("=" * 60+"\n")
print("Dataset Shape:", df.shape)
print(f"{'*'*70}\n ")



# 4. Display column names
print("\n"+"=" * 60)
print(f"{'='*10}>>>>>>>> 4.Display column names <<<<<<<<{'='*10}")
print("=" * 60+"\n")
print(df.columns)
print(f"{'*'*70}\n ")

# 5. Column names in list
print("\n"+"=" * 60)
print(f"{'='*10}>>>> 5.Display column names in List <<<<{'='*10}")
print("=" * 60+"\n")
print(df.columns.tolist())
print(f"{'*'*70}\n ")

# 6. Statistical summary
print("\n"+"=" * 60)
print(f"{'='*10}>>>> 6.Display Statistical Summary: <<<<{'='*10}")
print("=" * 60+"\n")
print(df.describe())
print(f"{'*'*70}\n ")

# 7. Check missing values
print("\n"+"=" * 60)
print(f"{'='*10}>>>>>>> 7.Display Missing Values: <<<<<<{'='*10}")
print("=" * 60+"\n")
print(df.isnull().sum())
print(f"{'*'*70}\n ")

# 8. Check final grade
print("\n"+"=" * 60)
print(f"{'='*10}>> 8.Display Final Grade Information: <<{'='*10}")
print("=" * 60+"\n")
print(df["G3"].describe())
print(f"{'*'*70}\n ")

# 9. how many students received each individual final grade
print("\n"+"=" * 80)
print(f"{'='*10}>>>>> 9.students received each individual final grade: <<<<<{'='*10}")
print("=" * 80+"\n")
print(df["G3"].value_counts().sort_index())
print(f"{'*'*70}\n ")

# 10. Correlation
print("\n"+"=" * 60)
print(f"{'='*10}>>>>>>>>>>> 10.Correlation: <<<<<<<<<<<<{'='*10}")
print("=" * 60+"\n")
print(df[["studytime", "absences", "failures", "G1", "G2", "G3"]].corr())
print(f"{'*'*70}\n ")

# 11. Correlation with final grade
print("\n"+"=" * 60)
print(f"{'='*10}>>> 11.Correlation with final grade: <<<{'='*10}")
print("=" * 60+"\n")
correlation = df.corr(numeric_only=True)
print(correlation["G3"].sort_values(ascending=False))
print(f"{'*'*70}\n ")

# 12. Missing values
print("\n"+"=" * 60)
print(f"{'='*10}>>>>>>>>>> 12.Missing values: <<<<<<<<<<{'='*10}")
print("=" * 60+"\n")
print(df.isnull().sum().sum())
print(f"{'*'*70}\n ")










