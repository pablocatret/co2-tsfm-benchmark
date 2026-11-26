"""Run the separately frozen 2025 campaign using the existing budgeted transport."""
import run_interval_calibration as engine

if __name__=='__main__':
    engine.OUT=engine.ROOT/'results/external_validation'
    engine.PLAN=engine.ROOT/'configs/external_validation_2025_execution_v1.0.json'
    engine.main()
