class Model:
    def predict(self, x): return [0.5 for _ in x]

def load_model():
    return Model()
