from returnguard.components.model_monitoring import ModelMonitoring
from returnguard.config.configuration import ConfigurationManager
from returnguard.entity.artifact_entity import ModelMonitoringArtifact


class MonitoringPipeline:
    """Standalone MLOps Data & Concept Drift Monitoring Pipeline."""

    def __init__(self) -> None:
        self.config_manager = ConfigurationManager()

    def run(self) -> ModelMonitoringArtifact:
        cfg = self.config_manager.get_model_monitoring_config()
        monitor = ModelMonitoring(config=cfg)
        return monitor.initiate_model_monitoring()


if __name__ == "__main__":
    MonitoringPipeline().run()
