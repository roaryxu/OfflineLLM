class ModelArchitectureError(Exception):
    """Exception raised when the loaded model's architecture is unknown to the inference backend."""
    def __init__(self, message="Unknown model architecture. The local inference backend needs to be updated."):
        self.message = message
        super().__init__(self.message)
