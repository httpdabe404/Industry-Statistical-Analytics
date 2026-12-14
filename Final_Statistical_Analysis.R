# INDUSTRY STATISTICAL ANALYTICS & PREDICTIVE INTELLIGENCE SYSTEM
# Dataset: UCI Online Retail

# 1. Install and load packages
packages <- c('readxl', 'dplyr', 'ggplot2', 'forecast', 'flexdashboard', 'rmarkdown')
for (p in packages) {
  if (!requireNamespace(p, quietly=TRUE)) install.packages(p)
  library(p, character.only=TRUE)
}

# 2. Import original dataset
retail <- read_excel('Online Retail.xlsx')

# 3. Data cleaning
retail$InvoiceNo <- as.character(retail$InvoiceNo)
retail$StockCode <- as.character(retail$StockCode)
retail$Description <- as.character(retail$Description)
retail$CustomerID <- as.character(retail$CustomerID)

retail_clean <- retail %>% distinct()
retail_clean <- retail_clean %>% filter(
  !is.na(InvoiceNo), !is.na(StockCode),
  !is.na(InvoiceDate), !is.na(Quantity), !is.na(UnitPrice)
)

retail_clean$IsCancelled <- ifelse(grepl('^C', retail_clean$InvoiceNo), 1, 0)
retail_clean$Revenue <- retail_clean$Quantity * retail_clean$UnitPrice

# 4. Save cleaned dataset
write.csv(retail_clean, '05_Cleaned_Dataset.csv', row.names=FALSE)

# 5. Prepare sales data
sales_data <- retail_clean %>% filter(IsCancelled==0, Quantity>0, UnitPrice>0)

# 6. Descriptive statistics
total_revenue <- sum(sales_data$Revenue)
total_transactions <- n_distinct(sales_data$InvoiceNo)
unique_products <- n_distinct(sales_data$StockCode)
print(c(total_revenue, total_transactions, unique_products))

# 7. Monthly sales analysis
sales_data$Month <- format(sales_data$InvoiceDate, '%Y-%m')
monthly_sales <- sales_data %>% group_by(Month) %>% summarise(Revenue=sum(Revenue), .groups='drop')

# 8. Inferential analysis
sales_data$Day <- weekdays(sales_data$InvoiceDate)
daily_sales <- sales_data %>% group_by(InvoiceNo, Day) %>% summarise(Total_Revenue=sum(Revenue), .groups='drop')
kruskal.test(Total_Revenue ~ Day, data=daily_sales)

# 9. Regression dataset
model_data <- sales_data %>% group_by(InvoiceNo) %>% summarise(
  Total_Revenue=sum(Revenue), Total_Quantity=sum(Quantity),
  Unique_Products=n_distinct(StockCode), Avg_UnitPrice=mean(UnitPrice),
  InvoiceDate=min(InvoiceDate), Day=weekdays(min(InvoiceDate)), .groups='drop'
)
model_data$Day <- as.factor(model_data$Day)
model_data <- model_data %>% arrange(InvoiceDate)

# 10. Train and test split
total_rows <- nrow(model_data)
train_end <- floor(total_rows*0.80)
train_data <- model_data[1:train_end, ]
test_data <- model_data[(train_end+1):total_rows, ]

# 11. Linear regression
linear_model <- lm(Total_Revenue ~ Total_Quantity + Unique_Products + Avg_UnitPrice + Day, data=train_data)
summary(linear_model)

# 12. Logistic regression
revenue_threshold <- median(train_data$Total_Revenue)
train_data$High_Value <- factor(ifelse(train_data$Total_Revenue > revenue_threshold, 1, 0))
test_data$High_Value <- factor(ifelse(test_data$Total_Revenue > revenue_threshold, 1, 0))
logistic_model <- glm(High_Value ~ Total_Quantity + Unique_Products + Avg_UnitPrice + Day, data=train_data, family=binomial)
summary(logistic_model)

# 13. ANCOVA and interaction analysis
ancova_model <- lm(Total_Revenue ~ Total_Quantity + Day, data=model_data)
anova(ancova_model)
ancova_interaction <- lm(Total_Revenue ~ Total_Quantity * Day, data=model_data)
anova(ancova_model, ancova_interaction)

# 14. Monthly time-series forecasting
monthly_ts <- ts(monthly_sales$Revenue, start=c(2010,12), frequency=12)
monthly_model <- auto.arima(monthly_ts)
forecast(monthly_model, h=3)

# 15. Weekly time-series forecasting
weekly_sales <- sales_data %>% mutate(Week=as.Date(cut(InvoiceDate, 'week', start.on.monday=TRUE))) %>% group_by(Week) %>% summarise(Revenue=sum(Revenue), .groups='drop') %>% arrange(Week)
weekly_ts <- ts(weekly_sales$Revenue, frequency=52)
weekly_model <- auto.arima(weekly_ts)
forecast(weekly_model, h=8)
