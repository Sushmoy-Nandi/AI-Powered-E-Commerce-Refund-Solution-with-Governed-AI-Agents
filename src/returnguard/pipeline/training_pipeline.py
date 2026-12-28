import argparse
import sys
from typing import Dict, Any

from returnguard.components.data_ingestion import DataIngestion
from returnguard.components.data_transformation import DataTransformation
from returnguard.components.data_validation import DataValidation
from returnguard.components.model_evaluation import ModelEvaluation
from returnguard.components.model_monitoring import ModelMonitoring
from returnguard.components.model_trainer import ModelTrainer
from returnguard.config.configuration import ConfigurationManager
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger


class TrainingPipeline:
    """Orchestrates the end-to-end ReturnGuard ML/DL Lifecycle: Ingestion -> Validation -> Transformation -> Training -> Evaluation -> Monitoring."""

    def __init__(self) -> None:
        self.config_manager = ConfigurationManager()

    def run_pipeline(self) -> Dict[str, Any]:
        try:
            logger.info("=================================================================")
            logger.info("Starting ReturnGuard End-to-End ML/DL Training & Evaluation Pipeline")
            logger.info("=================================================================")

            # Stage 1: Data Ingestion
            ingestion_cfg = self.config_manager.get_data_ingestion_config()
            ingestion = DataIngestion(config=ingestion_cfg)
            ingestion_artifact = ingestion.initiate_data_ingestion()

            # Stage 2: Data Validation
            validation_cfg = self.config_manager.get_data_validation_config()
            validation = DataValidation(
                config=validation_cfg, ingestion_artifact=ingestion_artifact
            )
            validation_artifact = validation.initiate_data_validation()

            # Stage 3: Data Transformation
            transform_cfg = self.config_manager.get_data_transformation_config()
            transformation = DataTransformation(
                config=transform_cfg,
                ingestion_artifact=ingestion_artifact,
                validation_artifact=validation_artifact,
            )
            transformation_artifact = transformation.initiate_data_transformation()

            # Stage 4: Model Trainer (Logistic Regression, Random Forest, XGBoost, PyTorch ReturnRiskNet)
            trainer_cfg = self.config_manager.get_model_trainer_config()
            trainer = ModelTrainer(
                config=trainer_cfg,
                transformation_artifact=transformation_artifact,
            )
            trainer_artifact = trainer.initiate_model_trainer()

            # Stage 5: Model Evaluation & SHAP Explainability
            eval_cfg = self.config_manager.get_model_evaluation_config()
            evaluation = ModelEvaluation(
                config=eval_cfg,
                transformation_artifact=transformation_artifact,
                trainer_artifact=trainer_artifact,
            )
            evaluation_artifact = evaluation.initiate_model_evaluation()

            # Stage 6: Model & Data Drift Monitoring Baseline
            monitor_cfg = self.config_manager.get_model_monitoring_config()
            monitoring = ModelMonitoring(config=monitor_cfg)
            monitoring_artifact = monitoring.initiate_model_monitoring()

            logger.info("=================================================================")
            logger.info("ReturnGuard ML/DL Pipeline Completed Successfully!")
            logger.info("=================================================================")

            return {
                "ingestion": ingestion_artifact,
                "validation": validation_artifact,
                "transformation": transformation_artifact,
                "trainer": trainer_artifact,
                "evaluation": evaluation_artifact,
                "monitoring": monitoring_artifact,
            }
        except Exception as e:
            raise ReturnGuardException(f"TrainingPipeline execution failed: {e}", sys) from e


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReturnGuard ML/DL Training Pipeline")
    parser.add_argument("--stage", type=str, default="all", help="Pipeline stage to execute")
    args = parser.parse_args()
    pipeline = TrainingPipeline()
    pipeline.run_pipeline()
