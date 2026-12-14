# frozen_string_literal: true

require 'rbtorch_ai'

backend = ARGV.fetch(0)
available = case backend
            when 'cuda' then RbTorchAI::Cuda.device_count.positive?
            when 'xpu' then RbTorchAI::Xpu.is_available
            else abort 'Użycie: ruby tools/device_probe.rb cuda|xpu'
            end
puts "#{backend.upcase} — #{available ? 'urządzenie dostępne' : 'brak dostępnego urządzenia'}"
