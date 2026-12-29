
from app.models.chest_detector_trainer import ChestDetectorTrainer


if __name__ == "__main__":

    trainer = ChestDetectorTrainer()

    trainer.train()

    trainer.plot_history()
