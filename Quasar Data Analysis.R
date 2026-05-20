library(FITSio)

file <- '/Users/lrapley5/Library/CloudStorage/OneDrive-Personal(2)/Documents/grad school/sem 4/intro to analytics/project/DR16Q_v4.fits'

data <- readFITS(file, hdu=1)

head(data)