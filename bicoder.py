# Creting the super class
class BiCoder:
    """
    Superclass for Encoder and Decoder class.
    """
    # Initializing the instance variables.
    def __init__(self, dataset_name):
        self._dataset_name = dataset_name
        self._latent_dim = None # latent dimension
        self._model = ""

    def forward(self, x):
        """
        Common method created to be overwritten.
        This is an abstract method
        """
        raise NotImplementedError("forward() must be overridden in Encoder and Decoder.")

    def get_dataset_name(self):
        '''Accessed the dataset name'''
        return self._dataset_name

    def get_latent_dim(self):
        '''Accesss the latent dimension'''
        return self._latent_dim
