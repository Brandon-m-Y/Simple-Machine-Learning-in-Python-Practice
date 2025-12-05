import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Open and save file to a variable
df = pd.read_csv(
    "student-mat.csv",
    sep=";")

# Print shape (cols, rows) of data set
print(f"Dataset shape: {df.shape}")
print(df.head())

# Plot histogram distribution of final math grades
plt.figure(figsize=(10,6))
sns.histplot(df['G3'], bins=20, kde=True, color='skyblue')
plt.title('Distribution of Final Math Grade (G3)')
plt.xlabel('G3 (0-20)')
plt.axvline(df['G3'].mean(), color='red', linestyle='--', label=f"Mean: {df['G3'].mean():.2f}")
plt.legend()
plt.show()


# Show relationships between G1, G2, G3
sns.pairplot(df[['G1','G2','G3']], height=2.5)
plt.suptitle('G1 → G2 → G3 Relationships', y=1.02)
plt.show()

# Final grade by gender boxplot distribution
plt.figure(figsize=(8,6))
sns.boxplot(x='sex', y='G3', data=df, palette='Set2')
plt.title('Final Grade (G3) by Gender')
plt.show()

# Final Grade by Study Time Boxplot Distributions
plt.figure(figsize=(10,6))
sns.boxplot(x='studytime', y='G3', data=df)
plt.title('Final Grade by Weekly Study Time')
plt.xlabel('Study time (1:<2h, 2:2-5h, 3:5-10h, 4:>10h)')
plt.show()

### Final Grade by Parental Education
# Melt the data for Medu and Fedu
df_long = pd.melt(df, id_vars=['G3'], value_vars=['Medu', 'Fedu'], var_name='Parent', value_name='Education')
df_long['Parent'] = df_long['Parent'].replace({'Medu': 'Mother', 'Fedu': 'Father'})

# Plot side-by-side boxplots
plt.figure(figsize=(12,6))
sns.boxplot(x='Education', y='G3', hue='Parent', data=df_long, palette={'Mother': 'lightcoral', 'Father': 'lightblue'})
plt.title('Final Grade (G3) by Parents\' Education Level')
plt.xlabel('Education Level (0=none, 1=primary, 2=5-9th, 3=secondary, 4=higher)')
plt.ylabel('G3 (0-20)')
plt.legend(title='Parent')
plt.show()

# Alcohol Consumption vs Grades Boxplot Distributions
fig, (ax1, ax2) = plt.subplots(1,2, figsize=(14,6))
sns.boxplot(x='Dalc', y='G3', data=df, ax=ax1)
ax1.set_title('Weekday Alcohol vs G3')
sns.boxplot(x='Walc', y='G3', data=df, ax=ax2)
ax2.set_title('Weekend Alcohol vs G3')
plt.show()

# Heatmap of Correlations (numeric variables)
plt.figure(figsize=(12, 10))
numeric_cols = df.select_dtypes(include='number')
sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.show()


# Dashboard (using plotly)
fig = px.scatter(df, x='G2', y='G3', color='sex', size='studytime', hover_data=['age','absences','Walc'])
fig.update_layout(title="G2 vs G3 colored by sex, sized by studytime")
fig.show()







