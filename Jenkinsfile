pipeline {
  agent any

  options {
    timestamps()
    skipDefaultCheckout(true)
  }

  environment {
    PYTHON = 'python3'
  }

  stages {
    stage('Checkout') {
      steps {
        checkout scm
      }
    }

    stage('Set up Python with uv') {
      steps {
        sh '''
          set -eu
          ${PYTHON} -V
          # Install uv if not present
          if ! command -v uv >/dev/null 2>&1; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
            export PATH="$HOME/.cargo/bin:$PATH"
          fi
          uv --version
          # Create and sync environment from lockfile
          uv sync --frozen
        '''
      }
    }

    stage('Test') {
      steps {
        sh '''
          set -eu
          # Ensure uv is in PATH
          export PATH="$HOME/.cargo/bin:$PATH"
          mkdir -p reports
          # Use uv to run pytest inside the managed environment
          uv run pytest -q --maxfail=1 --disable-warnings --junitxml=reports/junit.xml
        '''
      }
      post {
        always {
          junit 'reports/junit.xml'
          archiveArtifacts artifacts: 'reports/**', onlyIfSuccessful: false
        }
      }
    }
  }

  post {
    always {
      cleanWs()
    }
  }
}
