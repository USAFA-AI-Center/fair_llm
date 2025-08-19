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
          #!/bin/bash
          set -euxo pipefail
          ${PYTHON} -V
          # Install uv if not present
          if ! command -v uv >/dev/null 2>&1; then
            ${PYTHON} -m pip install --upgrade pip
            ${PYTHON} -m pip install uv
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
          #!/bin/bash
          set -euxo pipefail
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
