// Commissioning checks use only synthetic hardware reports in µm.
using System;
using System.IO;

namespace DsxDirect
{
    internal static class ParkingTests
    {
        private const uint Near = 25000000;
        private static readonly decimal[] Park = { 0m, 0m, 55500m };

        private static void Reject<T>(Action attempt) where T : Exception
        {
            try { attempt(); }
            catch (T) { return; }
            throw new Exception("Expected rejection: " + typeof(T).Name);
        }

        private static decimal[] NoRead()
        {
            throw new Exception("Unexpected pre-reference position query");
        }

        private static bool At(decimal[] point, bool confirmed)
        {
            return MotionVendor.VerifyBeforeInit("takeover", Near, Near, point, confirmed, () => point);
        }

        internal static void Run()
        {
            if (MotionVendor.VerifyBeforeInit("cold", Near, Near, null, false, NoRead))
                throw new Exception("Cold startup granted parking permission");
            Reject<InvalidOperationException>(() =>
                MotionVendor.VerifyBeforeInit("cold", Near, Near, null, true, NoRead));
            Reject<InvalidOperationException>(() =>
                MotionVendor.VerifyBeforeInit("cold", Near, Near, Park, false, NoRead));
            Reject<InvalidOperationException>(() =>
                MotionVendor.VerifyBeforeInit("takeover", Near, Near, null, false, NoRead));
            Reject<InvalidDataException>(() =>
                MotionVendor.VerifyBeforeInit("cold", Near, Near + 10, null, false, NoRead));
            Reject<InvalidDataException>(() =>
                MotionVendor.VerifyBeforeInit("takeover", Near, Near - 10, Park, true, NoRead));

            decimal[] normal = { 0.313m, -0.313m, 25000m };
            if (At(normal, false)) throw new Exception("Normal position should not require special handling");
            Reject<InvalidOperationException>(() => At(Park, false));
            Reject<InvalidOperationException>(() => At(normal, true));
            Reject<InvalidOperationException>(() => At(new[] { 0m, 0m, 25000.01m }, false));
            Reject<InvalidOperationException>(() => At(new[] { 0.313m, 0m, 55500m }, true));
            Reject<InvalidOperationException>(() => At(new[] { 0m, -0.313m, 55500m }, true));
            Reject<InvalidOperationException>(() => At(new[] { 0m, 0m, 55499.99m }, true));
            Reject<InvalidOperationException>(() => At(new[] { 0m, 0m, 55500.01m }, true));
            Reject<ArgumentOutOfRangeException>(() => At(new[] { 0m, 0m, 101000.01m }, true));
            Reject<ArgumentOutOfRangeException>(() => At(new[] { 50000.313m, 0m, 0m }, false));
            Reject<InvalidOperationException>(() =>
                MotionVendor.VerifyBeforeInit("takeover", Near, Near, Park, true, () => normal));
            Reject<InvalidOperationException>(() =>
                MotionVendor.VerifyBeforeInit("takeover", Near, Near, normal, false, () => new decimal[3]));
            int reads = 0;
            Reject<InvalidOperationException>(() =>
                MotionVendor.VerifyBeforeInit("takeover", Near, Near, Park, true, () => ++reads == 1 ? Park : normal));
            reads = 0;
            if (!MotionVendor.VerifyBeforeInit("takeover", Near, Near, Park, true, () => { ++reads; return Park; })
                || reads != 2)
                throw new Exception("Reviewed parking tuple must be checked twice");

            // Regardless of how INIT started, observation limits apply again.
            Reject<InvalidOperationException>(() => MotionVendor.VerifyBeforeLimit(Near, () => Park));
            Reject<InvalidDataException>(() => MotionVendor.VerifyBeforeLimit(Near, () => new decimal[2]));
            Reject<ArgumentOutOfRangeException>(() =>
                MotionVendor.VerifyBeforeLimit(Near, () => new[] { 0m, -50000.313m, 0m }));
            Reject<TimeoutException>(() => MotionVendor.VerifyBeforeLimit(Near, () => { throw new TimeoutException(); }));
            reads = 0;
            Reject<InvalidOperationException>(() =>
                MotionVendor.VerifyBeforeLimit(Near, () => ++reads == 1 ? normal : new decimal[3]));
            reads = 0;
            if (MotionVendor.VerifyBeforeLimit(Near, () => { ++reads; return normal; })[2] != 25000m || reads != 2)
                throw new Exception("Recheck both settled reports before applying limits");
        }
    }
}
