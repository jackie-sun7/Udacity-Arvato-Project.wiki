# Project Overview
Arvato Financial Solutions is a Germany-based company providing B2B financial Service. Utilizing the dataset from Arvato, the objectives of this project are as follows:

> 1.   Help the company identify the customer segment by unsupervised learning;
> 2.   Improve marketing efficiency by supervised learning models.

### Motivation
Mailing is one of the most comment marketing strategy. The marketing department sends out hundreds of mails every single day, but every mail has its cost. Therefore, mailing to the right people will increase the response rate and help the company decrease the marking expense. To find the 'right people', we explore the dataset from Arvato Financial Solutions to answer the two questions below.

# Problem Statement

### Customer segment report
 - Question: Which customer attributes are significantly differentiating from the non-customer population?
 - Metrics: **Percent of Customers in the group.** When a group in clustering result has a high percentage of customers, the attribute of this group can represent the customer segment of this company.
 - Strategy: Unsupervised learning(PCA and K-Means clustering)
 - Expected Solution: 

> 1.   Divide the population into several groups.
> 2.   Find the group which is most representative of the customer.
> 3.   Conclude the common characters of this group. 

### Marketing prediction analyze 
 - Question: Will a given candidate accept the company's offer through the marketing campaign?
 - Metrics:   Accuracy will assign an equal cost to false positives and false negatives. If the model predicts all candidates as false, the accuracy will still high if the dataset is highly imbalanced. Therefore, we need to separate false positives and false negatives, which means use precision, Recall, and AUC to show the ability of the classifier to distinguish between classes.
  
> 1.   **Precision**: the fraction of relevant instances among the retrieved instances.
> 2.   **Recall**: the fraction of the total amount of relevant instances that were actually retrieved. 
> 3.   **AUC**: the ability of a classifier to distinguish between classes when the number is greater than 50%, which means the model is better than a random classifier.

 - Strategy: Supervised Machine Learning
 - Expected Solution: Classifier with high AUC score.

# Data Exploration
## Data Introduction 
There are four datasets with the same attribute in this project as follows. Two Excel files provide detailed variable definitions.

![date_files](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/data_file.png)

`Udacity_AZDIAS_052018.csv` and `Udacity_CUSTOMERS_052018.csv` are for unsupervised learning; AZDIAS are attributes for the general population and CUSTOMERS are attributes for the company customers which contain three more columns for the customer types.

`Udacity_MAILOUT_052018_TRAIN.csv` and `Udacity_MAILOUT_052018_TEST.csv` are for supervised learning, which contains labels for whether mail marketing result. 

## Data Shape 
In the data exploration section, we first check the shape of the dataset as follows, so there are 366 variables in total.

    azdias.shape #(891221, 366)

Then, there are two findings for the dataset and need to solve in the data preprocessing session.

### Mixed data type in column
When reading the dataset, pandas will return a warning message, so need to handle this issue in preprocessing.

    interactiveshell.py:3057: DtypeWarning: Columns (18,19) have mixed types. Specify dtype option on import or set low_memory=False.
    interactivity=interactivity, compiler=compiler, result=result)


### Missing value in column 
Another findings when exploring the data is that many columns have the same missing rate, which may be caused by these columns from the same data source or have similar information. The bar chart of the missing rate table is as follows, and we could fill the missing value in same bar with the same method in the next step.

![df_missing](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/missing_plot.png)

### Outliers in column
Checking the distribution of each column is also vital to understand the data, `df.describe()` and `plot_df.hist()` are useful ways of exploring the data. The following histogram shows 'ANZ_HAUSHALTE_AKTIV', 'ANZ_STATISTISCHE_HAUSHALTE' has extreme value, we will handle deal with these outliers in the next step.

![df_hist](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/outlier.png)

### Little variance in column

When examing the distributions of every column, we find that there is one dominant value in many columns, so these columns are lack variance and convey little information for the prediction. The following chart shows the percentage of mode in each column, and we will drop some columns that lack variance in the data preprocessing step.
   
![df_mode](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/drop_variance.png)


# Data Preprocessing
According to the result of the Data explore step, there are four tasks we need to do in the Data Preprocessing section:
> 1.   **Conver mix type to int**
> 2.   **Fill missing value**
> 3.   **Handle outliers**
> 4.   **Drop columns lacking variance**

### Conver mix type to int

    azdias.dtypes[azdias.dtypes==object] # mixed type is read as object

    CAMEO_DEU_2015              object
    CAMEO_DEUG_2015             object
    CAMEO_INTL_2015             object
    D19_LETZTER_KAUF_BRANCHE    object
    EINGEFUEGT_AM               object
    OST_WEST_KZ                 object
    dtype: object

>    From the previous code, we know the columns above are mixed types. After checking the histogram, we can find the reason for the mixed type is that the data is the numerical value, but the missing is filled as 'X' or 'XX', so we convert it to '0'. 

### Fill missing value 

>    The description of the dataset mentions it uses 0 or -1 as `unknown` or `missing`, therefore we follow this pattern to fill missing value as below.
    
    azdias.fillna(0, inplace=True)

>    Drop the columns whose missing rate over 50%.
    
    azdias.drop(['EXTSEL992', 'KK_KUNDENTYP'], axis=1, inplace = True)

### Handle outliers
To cap the outlier, we check the quantile of these columns, and find both of them 75% quantiles is 9, so we use the following code to cap 'ANZ_HAUSHALTE_AKTIV', 'ANZ_STATISTISCHE_HAUSHALTE' with 9.

    for col in outlier_cols:
        azdias[col] = np.where(azdias[col]>9, 9, azdias[col])

### Drop columns lacking variance
With the code below, we will drop columns that contain more than 80% identical values. 

    drop_col = mode_df[mode_df['mode_cnt']>0.8].column.values

**After the four-step preprocessing above, now we have 310 variables in the dataset.**

# Data Visualization with Unsupervised Learning 
## Dimensionality Reduction

After we clean the dataset, we still have more than 300 attributes. The sparsity will have a negative effect on the clustering, so we will utilize PCA algorithm to reduce dimension. 

PCA is affected by scale, so apply StandarScaler before PCA. 

    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)

To find the optimal n component, we need to draw the explained variance ratio curve. As we can see in the below chart, 100 components can explain 90% variance. There we select 100 as PCA component number. 

![pca](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/pca.png)

## Clustering

After reducing the dimension to 100 variables, we will use K-means to divide the population into k groups. To find the optimal k groups, the within-cluster sum-of-squares is used to evaluate the group result. Try k from 2 to 20 as charts below.

![kmeans](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/kmeans.png)

>    According to the elbow method, we should choose 5, the elbow of the curve, as the group number. But the customer rate in 5 clusters do not give us meaningful insight, so we try 17 clusters, the flatting part of the curve, and draw the customer rate in each group as below.

![17group](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/17group.png)

>    From the chart above, we can find the top 3 target clusters are 1, 11, the top non-customer groups are 4, 13, 14.

The next step is to find the attributes differentiating the target group from the other groups.

>    Group 1 provides us most insights, as we can see the first variable is far higher than the other groups.

![cluster_center](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/cluster_center.png)


>    Since we have done PCA before, we can not directly tell what is the first variable. Therefore, we need to discover the loading of it.

![loading](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/loading.png)


Most of the top loadings are related to transaction activities, so the conclusion of unsupervised learning is that **our target customers are the people who have frequent transaction activities**. 

# Predictive Model Selection with Supervised Model

Inheriting  PCA with 100 components from the unsupervised learning part, and clean data method from the data wrangling part, the next part of the project is to build a predictive model with supervised learning.

### **Complications I**: Handle imbalanced dataset

In the first attempt, we try several models, but most of them give all of the test a false label. After furth explore the dataset, we find that our dataset is highly imbalanced. An imbalanced dataset will affect the algorithm to capture the character of true label, as we can see below our train set only contain 1% positive labels. 

    y_train.mean() # 0.012263757643135075

After research, we decide to use SMOTE to add neighbor positive labels to achieve half and half in the training set.

    sm = SMOTE(random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

The SMOT treatment helps us get enough positive labels, then we will apply the pipeline as follows to build the model.

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=100)),
        ('clf', different classifiers)
    ])
## Model Selection

There are 
# Refinement by Hyper-parameter Tunning
To obtain better performance and reduce overfitting, we perform GridSearchCV() to search for the best estimator.

According to the doc page of XGBoost, overfitting can be reduced by tunning the five parameters below: 

    parameters = {
        'clf__gamma': [0.7], #[i/10 for i in range(0,10)],
        'clf__max_depth': [i for i in range(3,7)],
        'clf__min_child_weight': [i for i in range(1,5)],
        'clf__subsample': [i/10 for i in range(7,11)],
        'clf__colsample': [i/10 for i in range(7,11)]
    }

>   `gamma`,  `max_depth`, `min_child_weight` is to avoid the algorithm evolute to capture too many details.

>   `subsample`,  `colsample` is to add the randomness when building the model.

# Model Evaluation and Validation

After GridSearchCV helps us pick the best parameter, we will use the best model to fit the dataset and evaluate the model by the confusion matrix.

    - precision is the fraction of relevant instances among the retrieved instances.
    - recall is the fraction of the total amount of relevant instances that were actually retrieved. 

![confusion matrix](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/precise-recall.png)

(chart and definition from https://en.wikipedia.org/wiki/Precision_and_recall)

The Area Under the Curve (AUC) is also the measure of the ability of a classifier to distinguish between classes when the number is greater than 50%, which means the model is better than a random classifier.

### In sample test result
![in-sample](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/in-sample.png)

### In sample test result
![off-sample](https://github.com/jackie-sun7/Udacity-Arvato-Project/blob/master/snapshot/off-sample.png)


# Reflection and Improvement

As we can see in the evaluation part, the model is still overfitting, even we spend 18 hours to do the hyper-parameter tuning.

The improvement opportunity may be realized by cloud computing, such as AWS. With the faster training speed, we can use RandomSearchCV or even not try other classifiers to obtain better performance.