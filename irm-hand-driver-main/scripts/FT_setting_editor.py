#!/usr/bin/env python
#
# ********* Feetech Motor Utility Script *********
#
# This script provides an interactive command-line interface to configure
# Feetech HTS/STS series smart servos.
#
# Features:
# 1. (Mode 0) Center Calibration: Interactively calibrates selected motors.
#
# 2. (Mode 1) Batch PID Editor: Sets the P, I, and D position gains for all
#    connected servos at once.
#
# 3. (Mode 2) Batch Generic Write: A powerful tool to write any value to a
#    specific register address on all or a selected subset of connected motors.
#
# 4. (Mode 3) Batch Generic Read: Reads and displays data from a specific
#    register address for all or a selected subset of connected motors.
#

from scservo_sdk import *
import sys
import os
import time
import threading

# Add the path to the scservo_sdk library
# The '..' assumes the script is in an 'examples' folder next to 'scservo_sdk'
# Adjust this path if your folder structure is different.
sys.path.append("..")

# --- Configuration ---
# Your serial port name.
# Windows: "COM1", "COM2", etc.
# Linux: "/dev/ttyUSB0", "/dev/ttyAMA0", etc.
# Mac: "/dev/tty.usbserial-*"
PORT_NAME = '/dev/ttyACM0'

# Baudrate for the motors
BAUDRATE = 1000000

# Motor ID scan range
MIN_ID = 0
MAX_ID = 50

# --- Control Table Addresses ---
SMS_STS_TORQUE_ENABLE = 40
SMS_STS_PRESENT_POSITION_L = 56
INST_RECENTER = 11

# --- PID EEPROM Registers (Position Loop) ---
SMS_STS_POS_P = 21 # Kp: Position Loop P Gain
SMS_STS_POS_D = 22 # Kd: Position Loop D Gain
SMS_STS_POS_I = 23 # Ki: Position Loop I Gain

# The desired center position value. The calibration command sets it to 2048.
TARGET_CENTER_POSITION = 2048

# --- Global variable for the position reading thread ---
stop_thread = threading.Event()


def position_reader_thread(packetHandler, motor_ids):
    """Display selected positions without issuing control commands."""
    while not stop_thread.is_set():
        positions = []
        for motor_id in motor_ids:
            if stop_thread.is_set():
                return
            try:
                position, _, result, error = packetHandler.ReadPosSpeed(motor_id)
                positions.append(f"ID {motor_id}: {position}" if result == COMM_SUCCESS and not error
                                 else f"ID {motor_id}: read failed")
            except Exception:
                positions.append(f"ID {motor_id}: read failed")
        sys.stdout.write("\r" + " | ".join(positions) + "    ")
        sys.stdout.flush()
        stop_thread.wait(0.1)


def ping_for_motors(packetHandler, include_errors=False):
    """Scans for available motors and returns a list of their IDs."""
    print("Pinging for motors...")
    available_ids = []
    for motor_id in range(MIN_ID, MAX_ID + 1):
        _, scs_comm_result, scs_error = packetHandler.ping(motor_id)
        if scs_comm_result == COMM_SUCCESS and (scs_error == 0 or include_errors):
            status = f" (device error 0x{scs_error:02X})" if scs_error else ""
            sys.stdout.write(f"\rFound motor with ID: {motor_id}{status}   ")
            sys.stdout.flush()
            available_ids.append(motor_id)
            time.sleep(0.01)
    print("\n")
    return available_ids


def select_motors_from_list(available_ids):
    """Select one or more discovered motors."""
    print(f"Available motor IDs: {available_ids}")
    print("Selected motors will be released immediately. Support the fingers first.")
    while True:
        try:
            choice = input("Enter IDs separated by commas or spaces, 'all', or 'q': ").strip().lower()
            if choice == 'q':
                return None
            chosen = available_ids[:] if choice == 'all' else [int(item) for item in choice.replace(',', ' ').split()]
            if not chosen or len(set(chosen)) != len(chosen) or any(item not in available_ids for item in chosen):
                print("Invalid or duplicate IDs. Choose from the available list.")
                continue
            return chosen
        except ValueError:
            print("Invalid input. Enter IDs separated by commas or spaces.")


def recenter_motor_command(packetHandler, scs_id):
    """Sends the raw, low-level recenter command (Instruction 11)."""
    txpacket = [0] * 6
    txpacket[2] = scs_id
    txpacket[3] = 2
    txpacket[4] = INST_RECENTER
    _, result, error = packetHandler.txRxPacket(txpacket)
    return result, error


def require_success(result, error, action):
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f"{action}: communication result {result}, device error 0x{error:02X}")


def release_calibration_motors(packetHandler, motor_ids):
    """Release selected motors in one sync frame and verify each response."""
    group = GroupSyncWrite(packetHandler, SMS_STS_TORQUE_ENABLE, 1)
    for motor_id in motor_ids:
        if not group.addParam(motor_id, [0]):
            raise RuntimeError(f"ID {motor_id}: cannot add motor to release command")
    result = group.txPacket()
    if result != COMM_SUCCESS:
        raise RuntimeError(f"Release command failed ({result}); some motors may have been released")
    for motor_id in motor_ids:
        torque, result, error = packetHandler.read1ByteTxRx(motor_id, SMS_STS_TORQUE_ENABLE)
        require_success(result, error, f"ID {motor_id}: torque readback")
        if torque != 0:
            raise RuntimeError(f"ID {motor_id}: torque is {torque}, not 0")


def check_secondary_ids(packetHandler, available_ids, motor_ids):
    """Do not write when a discovered motor has a conflicting secondary ID."""
    for motor_id in available_ids:
        secondary, result, error = packetHandler.read1ByteTxRx(motor_id, 7)
        require_success(result, error, f"ID {motor_id}: secondary ID readback")
        if secondary in motor_ids and secondary != motor_id:
            raise RuntimeError(f"ID {motor_id}: secondary ID {secondary} conflicts with a selected ID")


def calibrate_one_motor(packetHandler, motor_id):
    """Send a single calibration instruction and always attempt to re-lock."""
    calibrated = False
    calibration_attempted = False
    locked = False
    try:
        result, error = packetHandler.unLockEprom(motor_id)
        require_success(result, error, f"ID {motor_id}: EEPROM unlock")
        value, result, error = packetHandler.read1ByteTxRx(motor_id, SMS_STS_LOCK)
        require_success(result, error, f"ID {motor_id}: EEPROM unlock readback")
        if value != 0:
            raise RuntimeError(f"ID {motor_id}: EEPROM lock readback is {value}, not 0")
        time.sleep(0.05)
        calibration_attempted = True
        result, error = recenter_motor_command(packetHandler, motor_id)
        require_success(result, error, f"ID {motor_id}: calibration command")
        calibrated = True
        time.sleep(0.05)
    except Exception as exc:
        outcome = ("The calibration may have been applied; do not retry blindly."
                   if calibration_attempted else "Calibration command was not sent.")
        print(f"ID {motor_id}: {exc}. {outcome}")
    finally:
        try:
            result, error = packetHandler.LockEprom(motor_id)
            require_success(result, error, f"ID {motor_id}: EEPROM re-lock")
            value, result, error = packetHandler.read1ByteTxRx(motor_id, SMS_STS_LOCK)
            require_success(result, error, f"ID {motor_id}: EEPROM lock readback")
            if value != 1:
                raise RuntimeError(f"ID {motor_id}: EEPROM lock readback is {value}, not 1")
            locked = True
        except Exception as exc:
            print(f"ID {motor_id}: could not confirm EEPROM re-lock: {exc}")
    if not calibrated or not locked:
        return False
    try:
        position, result, error = packetHandler.ReadPos(motor_id)
        require_success(result, error, f"ID {motor_id}: position readback")
    except Exception as exc:
        print(f"{exc}. Calibration was sent; verify before retrying.")
        return False
    print(f"ID {motor_id}: calibration acknowledged, EEPROM locked, position {position} (center 2048).")
    if abs(position - TARGET_CENTER_POSITION) > 2:
        print(f"ID {motor_id}: position is not near 2048; check it before continuing.")
        return False
    return True


def calibrate_motors(packetHandler, motor_ids, available_ids):
    """Release, position and calibrate selected motors with one confirmation."""
    print(f"\n--- Calibrating motor IDs: {motor_ids} ---")
    try:
        check_secondary_ids(packetHandler, available_ids, motor_ids)
    except Exception as exc:
        print(f"Calibration cancelled before release: {exc}")
        return
    try:
        release_calibration_motors(packetHandler, motor_ids)
    except Exception as exc:
        print(f"Calibration cancelled: {exc}. Some motors may have been released.")
        return
    print("Selected motors released. Position them and keep them still.")
    print("Press Enter to calibrate all selected IDs, or type 'q' to cancel:")
    stop_thread.clear()
    reader = threading.Thread(target=position_reader_thread, args=(packetHandler, motor_ids))
    reader.start()
    try:
        choice = input().strip().lower()
    finally:
        stop_thread.set()
        reader.join()
    print()
    if choice:
        print("Calibration cancelled. Selected motors remain released.")
        return

    try:
        for motor_id in motor_ids:
            position, speed, result, error = packetHandler.ReadPosSpeed(motor_id)
            require_success(result, error, f"ID {motor_id}: feedback")
            torque, result, error = packetHandler.read1ByteTxRx(motor_id, SMS_STS_TORQUE_ENABLE)
            require_success(result, error, f"ID {motor_id}: torque")
            moving, result, error = packetHandler.ReadMoving(motor_id)
            require_success(result, error, f"ID {motor_id}: moving state")
            if torque != 0 or moving != 0 or speed != 0:
                raise RuntimeError(f"ID {motor_id}: motor is enabled or moving")
    except Exception as exc:
        print(f"Calibration cancelled before writing: {exc}")
        return

    for index, motor_id in enumerate(motor_ids):
        if not calibrate_one_motor(packetHandler, motor_id):
            print(f"Batch stopped. Remaining IDs not calibrated: {motor_ids[index + 1:]}")
            return
    print("Calibration commands completed. Selected motors remain released; check positions after power cycling.")


def get_pid_input():
    """Gets and validates PID values from the user."""
    while True:
        try:
            p_val = int(input("Enter P gain (0-254): "))
            d_val = int(input("Enter D gain (0-254): "))
            i_val = int(input("Enter I gain (0-254): "))
            if 0 <= p_val <= 254 and 0 <= d_val <= 254 and 0 <= i_val <= 254:
                return p_val, d_val, i_val
            else:
                print("Error: All values must be between 0 and 254.")
        except ValueError:
            print("Invalid input. Please enter numbers only.")


def batch_edit_pid(packetHandler):
    """Guides the user through batch editing PID gains for all connected motors."""
    print("\n--- Batch Editing PID Gains ---")
    available_ids = ping_for_motors(packetHandler)
    if not available_ids:
        print("No motors found to edit.")
        return
    print(f"The following motor IDs will be updated: {available_ids}")

    p_val, d_val, i_val = get_pid_input()
    confirm = input(f"\nThis will write P={p_val}, D={d_val}, I={i_val} to ALL {len(available_ids)} motors. \nAre you sure? (y/n): ")
    if confirm.lower() != 'y':
        print("Operation cancelled.")
        return

    print("\nStarting PID write process...")
    successful_writes = 0
    failed_ids = []
    for motor_id in available_ids:
        print(f"--- Processing Motor ID: {motor_id} ---")
        packetHandler.write1ByteTxRx(motor_id, SMS_STS_TORQUE_ENABLE, 0)
        time.sleep(0.05)
        
        scs_comm_result, _ = packetHandler.unLockEprom(motor_id)
        if scs_comm_result != COMM_SUCCESS:
            print(f"Error: Failed to unlock EEPROM for motor {motor_id}. Skipping.")
            failed_ids.append(motor_id)
            continue
        print(f"Motor {motor_id}: EEPROM unlocked.")
        time.sleep(0.05)

        p_res, _ = packetHandler.write1ByteTxRx(motor_id, SMS_STS_POS_P, p_val)
        time.sleep(0.01)
        d_res, _ = packetHandler.write1ByteTxRx(motor_id, SMS_STS_POS_D, d_val)
        time.sleep(0.01)
        i_res, _ = packetHandler.write1ByteTxRx(motor_id, SMS_STS_POS_I, i_val)
        time.sleep(0.01)

        if p_res != COMM_SUCCESS or d_res != COMM_SUCCESS or i_res != COMM_SUCCESS:
            print(f"Error: Failed to write PID values to motor {motor_id}.")
            failed_ids.append(motor_id)
        else:
            print(f"Motor {motor_id}: PID values written successfully.")
            
        lock_res, _ = packetHandler.LockEprom(motor_id)
        if lock_res != COMM_SUCCESS:
            print(f"CRITICAL ERROR: Failed to re-lock EEPROM for motor {motor_id}.")
            if motor_id not in failed_ids:
                failed_ids.append(motor_id)
        else:
            print(f"Motor {motor_id}: EEPROM re-locked.")
            if motor_id not in failed_ids:
                successful_writes += 1
        time.sleep(0.05)
        packetHandler.write1ByteTxRx(motor_id, SMS_STS_TORQUE_ENABLE, 1)

    print("\n--- Batch PID Edit Complete ---")
    print(f"Successfully updated {successful_writes} motors.")
    if failed_ids:
        print(f"Failed to update the following motor IDs: {list(set(failed_ids))}")


def get_generic_write_input():
    """Gets and validates address, length, and value from the user."""
    while True:
        try:
            address = int(input("Enter register address to write (e.g., 5 for ID): "))
            if not 0 <= address <= 255:
                print("Address must be between 0 and 255.")
                continue

            length = int(input("Enter data length in bytes (1, 2, or 4): "))
            if length not in [1, 2, 4]:
                print("Error: Length must be 1, 2, or 4.")
                continue

            max_val = (2**(length * 8)) - 1
            value = int(input(f"Enter value to write (0 - {max_val}): "))
            if not 0 <= value <= max_val:
                print(f"Error: Value must be between 0 and {max_val} for a {length}-byte length.")
                continue
            
            return address, length, value
        except ValueError:
            print("Invalid input. Please enter numbers only.")


def batch_generic_write(packetHandler):
    """Writes a custom value to a specified register address for all or a subset of motors."""
    print("\n--- Batch Generic Register Write ---")
    available_ids = ping_for_motors(packetHandler)
    if not available_ids:
        print("No motors found to edit.")
        return

    print("This mode allows writing a value to the same register on multiple motors.")
    print("\033[91mWARNING: Writing to incorrect registers can make motors unresponsive or damage them.\033[0m")
    
    print(f"Available motor IDs: {available_ids}")
    
    target_ids = []
    while True:
        choice = input("Write to ALL found motors? (y/n): ").strip().lower()
        if choice == 'y':
            target_ids = available_ids
            break
        elif choice == 'n':
            try:
                id_input = input("Enter the motor IDs to target, separated by commas (e.g., 1, 3, 5): ")
                selected_ids_str = [s.strip() for s in id_input.split(',')]
                # Filter out empty strings that can result from trailing commas
                potential_target_ids = [int(s) for s in selected_ids_str if s]
                
                invalid_ids = [sid for sid in potential_target_ids if sid not in available_ids]
                
                if invalid_ids:
                    print(f"Error: The following IDs are not available on the bus: {invalid_ids}")
                    continue
                
                if not potential_target_ids:
                    print("Error: No IDs were entered.")
                    continue

                target_ids = potential_target_ids
                break
            except ValueError:
                print("Invalid input. Please enter numbers separated by commas.")
        else:
            print("Invalid choice. Please enter 'y' or 'n'.")

    if not target_ids:
        print("No target motors selected. Operation cancelled.")
        return

    address, length, value = get_generic_write_input()

    print(f"\nTarget Motors:      {target_ids}")
    print(f"  Register Address:   {address} (0x{address:02X})")
    print(f"  Data Length:        {length} byte(s)")
    print(f"  Value to Write:     {value}")

    confirm = input(f"\nThis will write this data to the {len(target_ids)} selected motor(s). \nAre you absolutely sure? (y/n): ")
    if confirm.lower() != 'y':
        print("Operation cancelled.")
        return
        
    print("\nStarting batch write process...")
    successful_writes = 0
    failed_ids = []
    for motor_id in target_ids:
        print(f"--- Processing Motor ID: {motor_id} ---")
        packetHandler.write1ByteTxRx(motor_id, SMS_STS_TORQUE_ENABLE, 0)
        time.sleep(0.05)

        scs_comm_result, _ = packetHandler.unLockEprom(motor_id)
        if scs_comm_result != COMM_SUCCESS:
            print(f"Error: Failed to unlock EEPROM for motor {motor_id}. Skipping.")
            failed_ids.append(motor_id)
            continue
        print(f"Motor {motor_id}: EEPROM unlocked.")
        time.sleep(0.05)

        write_res = COMM_TX_FAIL
        if length == 1:
            write_res, _ = packetHandler.write1ByteTxRx(motor_id, address, value)
        elif length == 2:
            write_res, _ = packetHandler.write2ByteTxRx(motor_id, address, value)
        elif length == 4:
            write_res, _ = packetHandler.write4ByteTxRx(motor_id, address, value)

        if write_res != COMM_SUCCESS:
            print(f"Error: Failed to write data to motor {motor_id}.")
            failed_ids.append(motor_id)
        else:
            print(f"Motor {motor_id}: Wrote value {value} to address {address}.")

        lock_res, _ = packetHandler.LockEprom(motor_id)
        if lock_res != COMM_SUCCESS:
            print(f"CRITICAL ERROR: Failed to re-lock EEPROM for motor {motor_id}.")
            if motor_id not in failed_ids:
                failed_ids.append(motor_id)
        else:
            print(f"Motor {motor_id}: EEPROM re-locked.")
            if motor_id not in failed_ids:
                successful_writes += 1
        time.sleep(0.05)
        packetHandler.write1ByteTxRx(motor_id, SMS_STS_TORQUE_ENABLE, 1)

    print("\n--- Batch Write Complete ---")
    print(f"Successfully wrote to {successful_writes} motors.")
    if failed_ids:
        print(f"Failed to process the following motor IDs: {list(set(failed_ids))}")


def get_generic_read_input():
    """Gets and validates address and length from the user for a read operation."""
    while True:
        try:
            address = int(input("Enter register address to read from (e.g., 56 for Position): "))
            if not 0 <= address <= 255:
                print("Address must be between 0 and 255.")
                continue

            length = int(input("Enter data length in bytes to read (1, 2, or 4): "))
            if length not in [1, 2, 4]:
                print("Error: Length must be 1, 2, or 4.")
                continue
            
            return address, length
        except ValueError:
            print("Invalid input. Please enter numbers only.")


def batch_generic_read(packetHandler):
    """Reads a value from a specified register address for selected motors."""
    print("\n--- Batch Generic Register Read ---")
    available_ids = ping_for_motors(packetHandler)
    if not available_ids:
        print("No motors found to read from.")
        return

    print(f"Available motor IDs: {available_ids}")
    target_ids = []
    while True:
        choice = input("Read from ALL found motors? (y/n): ").strip().lower()
        if choice == 'y':
            target_ids = available_ids
            break
        elif choice == 'n':
            try:
                id_input = input("Enter the motor IDs to target, separated by commas (e.g., 1, 3, 5): ")
                selected_ids_str = [s.strip() for s in id_input.split(',')]
                potential_target_ids = [int(s) for s in selected_ids_str if s]
                
                invalid_ids = [sid for sid in potential_target_ids if sid not in available_ids]
                if invalid_ids:
                    print(f"Error: The following IDs are not available on the bus: {invalid_ids}")
                    continue
                
                if not potential_target_ids:
                    print("Error: No IDs were entered.")
                    continue
                
                target_ids = potential_target_ids
                break
            except ValueError:
                print("Invalid input. Please enter numbers separated by commas.")
        else:
            print("Invalid choice. Please enter 'y' or 'n'.")
            
    if not target_ids:
        print("No target motors selected. Operation cancelled.")
        return
        
    address, length = get_generic_read_input()
    print(f"\nReading {length} byte(s) from address {address} (0x{address:02X}) for motor(s): {target_ids}\n")

    for motor_id in target_ids:
        read_value, comm_result, error = (None, None, None)

        if length == 1:
            read_value, comm_result, error = packetHandler.read1ByteTxRx(motor_id, address)
        elif length == 2:
            read_value, comm_result, error = packetHandler.read2ByteTxRx(motor_id, address)
        elif length == 4:
            read_value, comm_result, error = packetHandler.read4ByteTxRx(motor_id, address)
        
        if comm_result == COMM_SUCCESS and error == 0:
            print(f"  Motor ID {motor_id:02d}: Value = {read_value}")
        else:
            comm_status = packetHandler.getTxRxResult(comm_result)
            error_status = packetHandler.getRxPacketError(error)
            print(f"  Motor ID {motor_id:02d}: \033[91mFAILED\033[0m. Comm: {comm_status}, Error: {error_status}")


def main():
    """Main program execution."""
    portHandler = PortHandler(PORT_NAME)
    packetHandler = sms_sts(portHandler)

    if not portHandler.openPort():
        print(f"Failed to open the port: {PORT_NAME}")
        return
    print(f"Succeeded to open the port: {PORT_NAME}")

    if not portHandler.setBaudRate(BAUDRATE):
        print(f"Failed to change the baudrate to {BAUDRATE}")
        portHandler.closePort()
        return
    print(f"Baudrate set to: {BAUDRATE}")

    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
        print("***********************************")
        print("* Feetech Motor Utility Script   *")
        print("***********************************")
        print("\nSelect an operation mode:")
        print("  0: Recenter motor(s) (Calibration)")
        print("  1: Batch edit PID gains for all motors")
        print("  2: Batch write to custom register (NOT TESTED, proceed with caution)")
        print("  3: Batch read from a custom register")
        print("  q: Quit")

        mode_choice = input("\nEnter your choice: ").strip().lower()

        if mode_choice == '0':
            available_ids = ping_for_motors(packetHandler, include_errors=True)
            if not available_ids:
                input("\nNo motors found. Press Enter to return to the main menu...")
                continue
            motor_ids_to_calibrate = select_motors_from_list(available_ids)
            if motor_ids_to_calibrate is not None:
                calibrate_motors(packetHandler, motor_ids_to_calibrate, available_ids)

        elif mode_choice == '1':
            batch_edit_pid(packetHandler)

        elif mode_choice == '2':
            batch_generic_write(packetHandler)

        elif mode_choice == '3':
            batch_generic_read(packetHandler)

        elif mode_choice == 'q':
            break
            
        else:
            print("Invalid choice. Please try again.")

        input("\nOperation complete. Press Enter to return to the main menu...")

    print("Closing port.")
    portHandler.closePort()


if __name__ == "__main__":
    main()
