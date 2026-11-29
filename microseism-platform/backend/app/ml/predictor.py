class Predictor:
    def __init__(self):
        self.model = {"name": "dummy"}

    def predict_one(self, features: dict) -> dict:
        # 简单规则占位
        risk = float(features.get("energy", 0)) * 0.1 + float(features.get("magnitude", 0)) * 0.5
        return {"risk_score": round(risk, 3), "magnitude_pred": round(features.get("magnitude", 0) * 1.02, 3)}
