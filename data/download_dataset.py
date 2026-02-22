import os
import urllib.request
import zipfile

def download_and_extract():
    url = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
    zip_path = "dataset-resized.zip"
    
    print("Downloading dataset...")
    urllib.request.urlretrieve(url, zip_path)
    
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("dataset")
    
    os.remove(zip_path)
    print("Dataset ready!")

if __name__ == "__main__":
    download_and_extract()