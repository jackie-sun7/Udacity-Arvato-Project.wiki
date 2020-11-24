# Project Overview
Arvato Financial Solutions is a Germany-based company providing B2B financial Service. Utilizing the dataset from Arvato, the objectives of this project are as follows:

> 1.   Help the company identify the customer segment by unsupervised learning;
> 2.   Improve marketing efficiency by supervised learning models.

# Problem Statement

### Customer segment report
 - Question: Which customer attributes are significantly differentiating from the non-customer population?
 - Metrics: **Percent of Customers in the group.** When a group in clustering result has a high percentage of customers, the attribute of this group can represent the customer segment of this company.

### Marketing prediction analyze 
 - Question: Will a given candidate accept the company's offer through the marketing campaign?
 - Metrics: **Success Rate of Marketing.** The machine learning model needs to improve the success rate compared with random campaigns.

# Data Exploration
## Data Introduction 
There are four datasets with the same attribute in this project as follows. Two Excel files provide detailed variable definitions.

![date_files](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/data_file.png)

Udacity_AZDIAS_052018.csv and Udacity_CUSTOMERS_052018.csv are for unsupervised learning; AZDIAS are attributes for the general population and CUSTOMERS are attributes for the company customers which contain three more columns for the customer types.

Udacity_MAILOUT_052018_TRAIN.csv and Udacity_MAILOUT_052018_TEST.csv are for supervised learning, which contains labels for whether mail marketing result. 

## Data Shape 
In the data exploration section, we first check the shape of the dataset as follows, so there are 366 variables in total.

    azdias.shape #(891221, 366)

Then, there are two findings for the dataset and need to solve in the data preprocessing session.

### Mixed data type in column
When reading the dataset, pandas will return a warning message, so need to handle this issue in preprocessing.

    interactiveshell.py:3057: DtypeWarning: Columns (18,19) have mixed types. Specify dtype option on import or set low_memory=False.
    interactivity=interactivity, compiler=compiler, result=result)


### Missing value in column 
Another findings when exploring the data is that many columns have the same missing rate, which may be caused by these columns from the same data source or have similar information. The head of the missing rate table is as follows, and we could use this table to fill the missing value in the next step.

**Last but not least, checking the distribution of each column is also vital to understand the data, `df.describe()` and histograms are useful ways of exploring the data.**


# Data Preprocessing
    azdias.dtypes[azdias.dtypes==object] # mixed type is read as object

    CAMEO_DEU_2015              object
    CAMEO_DEUG_2015             object
    CAMEO_INTL_2015             object
    D19_LETZTER_KAUF_BRANCHE    object
    EINGEFUEGT_AM               object
    OST_WEST_KZ                 object
    dtype: object
# Data Visualization

# Implementation
# Refinement 
# Model Evaluation and Validation
# Reflection and Improvement