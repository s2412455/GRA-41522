# dataloader.py
import os
import subprocess
import numpy as np
import pickle
import tensorflow as tf

# Training data urls

MNIST_BW_URL = (
    "https://www.dropbox.com/scl/fi/fjye8km5530t9981ulrll/mnist_bw.npy"
    "?rlkey=ou7nt8t88wx1z38nodjjx6lch&st=5swdpnbr&dl=0")

MNIST_COLOR_URL = (
    "https://www.dropbox.com/scl/fi/w7hjg8ucehnjfv1re5wzm/mnist_color.pkl"
    "?rlkey=ya9cpgr2chxt017c4lg52yqs9&st=ev984mfc&dl=0")

# Test data URLs

MNIST_BW_TEST_URL = ("https://www.dropbox.com/scl/fi/dj8vbkfpf5ey523z6ro43/mnist_bw_te.npy"
                     "?rlkey=5msedqw3dhv0s8za976qlaoir&st=nmu00cvk&dl=0")

MNIST_BW_TEST_LABELS_URL = (
    "https://www.dropbox.com/scl/fi/8kmcsy9otcxg8dbi5cqd4/mnist_bw_y_te.npy"
    "?rlkey=atou1x07fnna5sgu6vrrgt9j1&st=m05mfkwb&dl=0")

MNIST_COLOR_TEST_URL = (
    "https://www.dropbox.com/scl/fi/w08xctj7iou6lqvdkdtzh/mnist_color_te.pkl"
    "?rlkey=xntuty30shu76kazwhb440abj&st=u0hd2nym&dl=0")

MNIST_COLOR_TEST_LABELS_URL = (
    "https://www.dropbox.com/scl/fi/fkf20sjci5ojhuftc0ro0/mnist_color_y_te.npy"
    "?rlkey=fshs83hd5pvo81ag3z209tf6v&st=99z1o18q&dl=0")


class DataLoader:
    """
    Simple DataLoader used by train_vae.py
    a)chooses dataset (BW or color) from dset.
    b)downloads train and test with wget.
    c)Performs preprocessing.
    d)creates tf.data.Datasets for train and test.
    """

    def __init__(self, dset, batch_size= 64, download_dir = "data"):
        ''' 
        dset: dataset name, can be mnist_bw or mnist_color
        
        '''
        self._dset = dset
        self._batch_size = batch_size
        self._download_dir = download_dir
        os.makedirs(download_dir, exist_ok=True)

        # Choose URL and based on dataset name
        if dset == "mnist_bw":
            self._url = MNIST_BW_URL
        elif dset == "mnist_color":
            self._url = MNIST_COLOR_URL
        else:
            raise ValueError("Unknown dataset: " + dset)

        # Train data download and loading
        train_path = self._download_with_wget(self._url)
        print(f"Message: data file is expected at:{train_path}")

        train_arr = self._load_array(train_path)
        train_processed = self._preprocess(train_arr)
        self._tr_data = (tf.data.Dataset.from_tensor_slices(train_processed).shuffle(10000).batch(batch_size))

        # Test Data download and loading
        # Using conditional statement to download test data from the correct link
        if dset == "mnist_bw":
            test_path = self._download_with_wget(MNIST_BW_TEST_URL)
        elif dset == "mnist_color":
            test_path = self._download_with_wget(MNIST_COLOR_TEST_URL)
        else:
            test_path = None # should be avoided

        test_arr = self._load_array(test_path)
        test_processed = self._preprocess(test_arr)
        self._te_data = tf.data.Dataset.from_tensor_slices(test_processed).batch(batch_size)

        #Test Labels downlod and loading
        # using conditional to downlaod test labeld from the correct link
        if dset == "mnist_bw":
            y_path = self._download_with_wget(MNIST_BW_TEST_LABELS_URL)
        elif dset == "mnist_color":
            y_path = self._download_with_wget(MNIST_COLOR_TEST_LABELS_URL)
        else:
            y_path = None

        if y_path is not None:
            self._te_labels = np.load(y_path)
        else:
            self._te_labels = None


    def _download_with_wget(self, url):
        ''' use of wget to download data from dropbox.'''
        
        basename = url.split("?")[0].split("/")[-1] # Need to split the url to download
        local_path = os.path.join(self._download_dir, basename)

        if os.path.exists(local_path): # Checking if the file already exists
            print(f"Message:File already exists, skipping download: {local_path}")
            return local_path

        print(f"Message:Downloading with wget:\n  {url}")
        cmd = ["wget", "-O", local_path, url] # wihtout this the get in my pc does not work.

        subprocess.run(cmd, check=True) # Downloading the data from link
        print(f"Message: File is saved to: {local_path}")
        return local_path # File path where the file is save.

    def _load_array(self, path):
        ''' Checks the file extension to load.'''
        if path.endswith(".npy"):
            return np.load(path)
        if path.endswith(".pkl"):
            return pickle.load(open(path, "rb"))
        raise ValueError("Unsupported file type: " + path)

    def _preprocess(self, arr):
        ''' Scaling and vectorizing the data '''

        if self._dset == "mnist_bw":
            # scale and vectorization
            return (arr.astype("float32") / 255.0).reshape(arr.shape[0], 784)

        if self._dset == "mnist_color":
            # selected m0 as the key
            return arr["m0"].astype("float32")
        raise ValueError("Unknown dataset name")


    def get_training_data(self):
        """ Return the tf.data.Dataset used for training."""
        return self._tr_data

    def get_test_data(self):
        """ Return the tf.data.Dataset for the test set."""
        return self._te_data

    def get_test_labels(self):
        "" "Return the numpy array of test labels."""
        return self._te_labels
