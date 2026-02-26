import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv(r"C:\Users\saini\Downloads\archive (2)\credit_risk_dataset.csv")

# Basic data exploration and cleaning the data for better understanding annd results 
print(data.head(5))
print(data.info())
print(data.describe())
print(data.dropna(inplace=True))
print(data.isnull().sum())
print(data.drop_duplicates(inplace=True))
print(data.shape)


loan_stuts = data['loan_status'].value_counts(normalize=True) * 100  # 0 - ka matlb h Customer paid loan properly ✅ and 1 - ka matlb h Customer ne loan time pe repay nhi kiya ❌
print(loan_stuts)


# Visualize the distribution of loan status
plt.pie(loan_stuts, labels=loan_stuts.index, autopct='%1.1f%%', startangle=90 , colors=['green', 'red'])
plt.title('Distribution of Loan Status')
plt.tight_layout()
plt.legend(title='Loan Status', loc='upper right')
plt.savefig('loan_status_distribution.png')  # Save the figure as a PNG file
plt.show()

# histogran of loan amount  and kde = True 
plt.figure(figsize=(10, 6))
sns.histplot(data['loan_amnt'], kde=True, color='blue')
plt.title('Distribution of Loan Amount')
plt.xlabel('Loan Amount')
plt.ylabel('Frequency')
plt.savefig('histplot of loan amount.png')  # Save the figure as a PNG file
plt.show()


# Boxplot of loan amount by loan status -  isme hume dekhna h ki loan amount ka distribution loan status ke hisab se kaisa h
plt.figure(figsize=(10, 6))
sns.boxplot(x='loan_status', y='loan_amnt', data=data, palette='Set2')
plt.title('Boxplot of Loan Amount VS Loan Status')
plt.xlabel('Loan Status')
plt.ylabel('Loan Amount')
plt.savefig('boxplot of loan amount vs loan status.png')  # Save the figure as a PNG file
plt.show()

#  loan_intent ke hisab se loan amount ka distribution dekhna h 

intent_loan = data["loan_intent"].unique()  # To check the unique values in loan_intent column


plt.figure(figsize = (10, 6))
sns.boxplot(x ="loan_intent" , y = "loan_amnt", data=data , palette='Set3')
plt.title("Loan Amount by Loan Intent")
plt.xlabel("Loan Intent")
plt.ylabel("Loan Amount")
plt.tight_layout()
plt.xticks(rotation=10)  # Rotate x-axis labels for better readability
plt.savefig('loan amount  vs loan intent.png')  # Save the figure as a PNG file
plt.show()



# person_income VS loan_int_rate 
# plt.figure(figsize=(10, 6))
# sns.scatterplot(
#     x="loan_int_rate",
#     y="person_income",
#     data=data,
#     hue="loan_status",
#     palette="Set1",
#     alpha=0.6
# )
# plt.title("Person Income vs Loan Interest Rate")
# plt.xlabel("Loan Interest Rate")
# plt.ylabel("Person Income")
# plt.legend(title="Loan Status")
# plt.tight_layout()
# plt.show()


#better way to visualize relation 

sns.lmplot(x="loan_int_rate",y="person_income",data=data,hue="loan_status",aspect=1.5)  #lmplot is used to plot regression line along with scatter plot.
plt.title("Person Income vs Loan Interest Rate with Regression Line")
plt.savefig('person income vs loan interest rate with regression line.png')  # Save the figure as a PNG file
plt.show()



emp_loan_status =  data.groupby('loan_status')['person_emp_length'].mean()
print(emp_loan_status)
# employee length ke hisab se loan status ka distribution dekhna h
plt.figure(figsize=(10, 6))
sns.barplot( x='loan_status', y='person_emp_length', data = data  ,  palette='Set2')
plt.title('Average Employee Length by Loan Status')
plt.xlabel('Loan Status  (0 = Paid, 1 = Default)')
plt.ylabel('Average Employee Length (Years)')
plt.savefig('average employee length by loan status.png')  # Save the figure as a PNG file
plt.show()

# 0 - ka matlb h Customer paid loan properly ✅ and 1 - ka matlb h Customer ne loan time pe repay nhi kiya ❌

# person_home_ownership ke hisab se loan status ka distribution dekhna h
home_ownership_loan_sts = data.groupby('loan_status')['person_home_ownership'].value_counts(normalize=True).unstack()  # unstack() is used to pivot the data for better visualization
plt.figure(figsize=(10, 6))
home_ownership_loan_sts.plot(kind='bar', stacked=False, color=['skyblue', 'salmon'])
plt.title('Home Ownership Distribution by Loan Status')
plt.xlabel('Loan Status (0 = Paid, 1 = Default)')
plt.ylabel('Proportion of Home Ownership')
plt.legend(title='Home Ownership', loc='upper right')
plt.savefig('home ownership distribution by loan status.png')  # Save the figure as a PNG file
plt.show()


sns.kdeplot( data=data, x="loan_int_rate",  hue="loan_status", fill=True
)  # kdeplot ka use h ki ye curve ke form me distribution dikhata h aur fill=True se area fill ho jata h

plt.title("Kernel Density Estimate of Loan Interest Rate by Loan Status")
plt.xlabel("Loan Interest Rate")
plt.ylabel("Density")  # density ka matlab h ki ye hume batata h ki kisi specific loan interest rate ke aas paas kitne log hai jinki loan status 0 ya 1 hai, isse hume ye samajhne me madad milti h ki loan interest rate ke hisab se logon ka loan status kaisa h
plt.legend(title="Loan Status")
plt.savefig('kdeplot of loan interest rate by loan status.png')  # Save the figure as a PNG file
plt.show()


# loan_grade ke hisab se loan status ka distribution dekhna h
grade_loan_status = data.groupby('loan_grade')['loan_status'].value_counts(normalize=True).unstack()

grade_loan_status.plot(kind='bar',stacked=True,figsize=(8,6), color=['lightgreen', 'salmon'])
plt.title("Loan Status Distribution by Loan Grade")
plt.xlabel("Loan Grade")
plt.ylabel("Proportion")  #y-axis pe jo data ye show kar raha h wo proportion h, iska matlab h ki ye hume batata h ki har loan grade me kitne logon ka loan status 0 (paid) hai aur kitne logon ka loan status 1 (default) hai, isse hume ye samajhne me madad milti h ki loan grade ke hisab se logon ka loan status kaisa h
plt.legend(title="Loan Status (0=Paid, 1=Default)")
plt.tight_layout()
plt.savefig('loan status distribution by loan grade.png')  # Save the figure as a PNG file
plt.show()


# cb_person_default_on_file ke hisab se loan status ka distribution dekhna h

default_on_file_loan_status = data.groupby('cb_person_default_on_file')['loan_status'].value_counts(normalize=True).unstack()
default_on_file_loan_status.plot(kind='bar', stacked=True, figsize=(8, 6), color=['lightblue', 'salmon'])
plt.title("Loan Status Distribution by Default on File")
plt.xlabel("Default on File (N=No, Y=Yes)")
plt.ylabel("Proportion")
plt.legend(title="Loan Status (0=Paid, 1=Default)")
plt.tight_layout()
plt.savefig('loan status distribution by default on file.png')  # Save the figure as a PNG file
plt.show()


# loan_percent_income ke hisab se loan status ka distribution dekhna h
plt.figure(figsize=(10, 6))
sns.boxplot(x='loan_status', y='loan_percent_income', data=data, palette='Set3')
plt.title("Loan Percent Income by Loan Status")
plt.xlabel("Loan Status (0=Paid, 1=Default)")
plt.ylabel("Loan Percent Income")
plt.savefig('loan percent income by loan status.png')  # Save the figure as a PNG file
plt.show()

